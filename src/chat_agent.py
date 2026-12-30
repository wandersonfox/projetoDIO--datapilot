"""Agente "Converse com os Dados" do DataPilot.

Suporta provedores LLM reais (via API REST com biblioteca padrão, sem dependências extras):
- Gemini (GEMINI_API_KEY / GOOGLE_API_KEY)
- OpenAI (OPENAI_API_KEY)
- Groq (GROQ_API_KEY)
- OpenRouter (OPENROUTER_API_KEY)
- Ollama local (OLLAMA_HOST)

Quando nenhuma chave de API está configurada, utiliza um motor analítico local
baseado em pandas + src/metrics.py para responder perguntas diretamente dos dados.
"""

from __future__ import annotations

import json
import os
import re
import unicodedata
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pandas as pd

import metrics

BASE_DIR = Path(__file__).resolve().parent.parent
ENV_FILE = BASE_DIR / ".env"

PROVIDERS: dict[str, dict[str, Any]] = {
    "gemini": {
        "label": "Google Gemini",
        "env_key": "GEMINI_API_KEY",
        "alt_env_keys": ["GOOGLE_API_KEY"],
        "default_model": "gemini-2.5-flash",
        "needs_key": True,
        "hint": "Gratuito no Google AI Studio (aistudio.google.com)",
    },
    "groq": {
        "label": "Groq",
        "env_key": "GROQ_API_KEY",
        "alt_env_keys": [],
        "default_model": "llama-3.3-70b-versatile",
        "needs_key": True,
        "base_url": "https://api.groq.com/openai/v1/chat/completions",
        "hint": "Camada gratuita rápida em console.groq.com",
    },
    "openai": {
        "label": "OpenAI",
        "env_key": "OPENAI_API_KEY",
        "alt_env_keys": [],
        "default_model": "gpt-4o-mini",
        "needs_key": True,
        "base_url": "https://api.openai.com/v1/chat/completions",
        "hint": "Chave obtida em platform.openai.com",
    },
    "openrouter": {
        "label": "OpenRouter",
        "env_key": "OPENROUTER_API_KEY",
        "alt_env_keys": [],
        "default_model": "meta-llama/llama-3.3-70b-instruct:free",
        "needs_key": True,
        "base_url": "https://openrouter.ai/api/v1/chat/completions",
        "hint": "Acesso unificado a vários modelos em openrouter.ai",
    },
    "ollama": {
        "label": "Ollama (Local)",
        "env_key": "OLLAMA_HOST",
        "alt_env_keys": [],
        "default_model": "llama3.2",
        "needs_key": False,
        "default_host": "http://127.0.0.1:11434",
        "hint": "Modelos 100% locais e offline (ollama.com)",
    },
}

MONTH_PT = {
    1: ("janeiro", "jan"),
    2: ("fevereiro", "fev"),
    3: ("março", "mar", "marco"),
    4: ("abril", "abr"),
    5: ("maio", "mai"),
    6: ("junho", "jun"),
    7: ("julho", "jul"),
    8: ("agosto", "ago"),
    9: ("setembro", "set"),
    10: ("outubro", "out"),
    11: ("novembro", "nov"),
    12: ("dezembro", "dez"),
}

MONTH_LABEL = {
    "01": "Jan", "02": "Fev", "03": "Mar", "04": "Abr",
    "05": "Mai", "06": "Jun", "07": "Jul", "08": "Ago",
    "09": "Set", "10": "Out", "11": "Nov", "12": "Dez",
}


def load_dotenv(path: Path = ENV_FILE) -> dict[str, str]:
    """Lê pares KEY=VALUE do .env sem depender de python-dotenv."""
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key:
            values[key] = val
    return values


def save_env_vars(updates: dict[str, str], path: Path = ENV_FILE) -> None:
    """Atualiza ou adiciona chaves no .env preservando comentários e outras variáveis."""
    lines: list[str] = []
    if path.exists():
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()

    remaining = dict(updates)
    new_lines: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            key = stripped.split("=", 1)[0].strip()
            if key in remaining:
                val = remaining.pop(key)
                if val != "":
                    new_lines.append(f"{key}={val}")
                continue
        new_lines.append(line)

    for key, val in remaining.items():
        if val != "":
            new_lines.append(f"{key}={val}")

    path.write_text("\n".join(new_lines).rstrip() + "\n", encoding="utf-8")


def _get_env(key: str, dotenv: dict[str, str]) -> str:
    return (dotenv.get(key) or os.environ.get(key) or "").strip()


def get_provider_key(provider: str, dotenv: dict[str, str] | None = None) -> str:
    dotenv = dotenv if dotenv is not None else load_dotenv()
    cfg = PROVIDERS.get(provider)
    if not cfg:
        return ""
    for k in [cfg["env_key"], *cfg.get("alt_env_keys", [])]:
        val = _get_env(k, dotenv)
        if val:
            return val
    return ""


def get_llm_status() -> dict[str, Any]:
    """Retorna status seguro dos provedores (nunca expõe chaves em texto puro)."""
    dotenv = load_dotenv()
    selected = _get_env("DATAPILOT_LLM_PROVIDER", dotenv).lower() or "auto"
    saved_model = _get_env("DATAPILOT_LLM_MODEL", dotenv)

    providers_info: list[dict[str, Any]] = []
    auto_provider: str | None = None
    for pid, cfg in PROVIDERS.items():
        key_val = get_provider_key(pid, dotenv)
        configured = bool(key_val) if cfg["needs_key"] else bool(key_val)
        if configured and auto_provider is None and pid != "ollama":
            auto_provider = pid
        providers_info.append(
            {
                "id": pid,
                "label": cfg["label"],
                "env_key": cfg["env_key"],
                "default_model": cfg["default_model"],
                "needs_key": cfg["needs_key"],
                "configured": configured,
                "hint": cfg["hint"],
            }
        )

    if selected == "local":
        active = "local"
    elif selected == "auto":
        active = auto_provider or "local"
    elif selected in PROVIDERS:
        cfg = PROVIDERS[selected]
        if not cfg["needs_key"] or get_provider_key(selected, dotenv):
            active = selected
        else:
            active = "local"
    else:
        active = auto_provider or "local"

    active_model = ""
    if active in PROVIDERS:
        active_model = saved_model or PROVIDERS[active]["default_model"]

    return {
        "selected": selected,
        "active": active,
        "active_label": PROVIDERS[active]["label"] if active in PROVIDERS else "Modo Local (Pandas)",
        "active_model": active_model,
        "saved_model": saved_model,
        "providers": providers_info,
    }


def save_llm_config(provider: str, api_key: str | None = None, model: str | None = None) -> dict[str, Any]:
    """Salva configurações de LLM no .env (ignorado pelo Git)."""
    provider = (provider or "auto").strip().lower()
    if provider not in ("auto", "local", *PROVIDERS.keys()):
        raise ValueError(f"Provedor inválido: {provider}")

    updates: dict[str, str] = {"DATAPILOT_LLM_PROVIDER": provider}
    if model is not None:
        model_clean = model.strip()
        if model_clean:
            updates["DATAPILOT_LLM_MODEL"] = model_clean
        else:
            updates["DATAPILOT_LLM_MODEL"] = ""

    if api_key is not None and api_key.strip():
        if provider in PROVIDERS:
            updates[PROVIDERS[provider]["env_key"]] = api_key.strip()
        elif provider == "auto":
            raise ValueError("Selecione um provedor específico antes de salvar uma chave de API.")

    save_env_vars(updates)
    return get_llm_status()


def _fmt_brl(val: float) -> str:
    return f"R$ {val:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


def _fmt_int(val: int) -> str:
    return f"{int(val):,}".replace(",", ".")


def _fmt_pct(val: float) -> str:
    return f"{val:.1f}%".replace(".", ",")


def _fmt_mes(ym: str) -> str:
    parts = str(ym).split("-")
    if len(parts) == 2 and parts[1] in MONTH_LABEL:
        return f"{MONTH_LABEL[parts[1]]}/{parts[0][2:]}"
    return str(ym)


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFKD", str(text).lower())
    return "".join(ch for ch in text if not unicodedata.combining(ch))


def build_data_context(df: pd.DataFrame, active_filters: dict[str, str] | None = None) -> dict[str, Any]:
    """Monta um resumo numérico enxuto e exato do DataFrame filtrado para o LLM."""
    valid = metrics.completed_orders(df)
    cancelled = df[df["status"] == "cancelado"]

    rev = float(metrics.total_revenue(df))
    orders = int(metrics.total_orders(df))
    items = int(metrics.products_sold(df))
    clients = int(metrics.unique_clients(df))
    ticket = float(metrics.average_ticket_value(df))
    cancel_rate = float(metrics.cancellation_fee(df))
    total_all = int(df["pedido_id"].nunique())
    cancelled_orders = int(cancelled["pedido_id"].nunique())
    lost_rev = float(cancelled["receita"].sum())

    def summarize(col: str, limit: int = 12) -> list[dict[str, Any]]:
        if df.empty:
            return []
        ok_grp = (
            valid.groupby(col)
            .agg(receita=("receita", "sum"), pedidos_ok=("pedido_id", "nunique"), qtd=("quantidade", "sum"))
            if not valid.empty
            else pd.DataFrame(columns=["receita", "pedidos_ok", "qtd"])
        )
        all_grp = df.groupby(col).agg(pedidos_total=("pedido_id", "nunique"))
        can_grp = (
            cancelled.groupby(col).agg(pedidos_cancelados=("pedido_id", "nunique"))
            if not cancelled.empty
            else pd.DataFrame(columns=["pedidos_cancelados"])
        )
        merged = all_grp.join(ok_grp, how="left").join(can_grp, how="left").fillna(0)
        merged["taxa_cancelamento_pct"] = (
            merged["pedidos_cancelados"] / merged["pedidos_total"].replace(0, 1) * 100
        )
        merged = merged.sort_values("receita", ascending=False).head(limit)
        out = []
        for idx, r in merged.iterrows():
            out.append(
                {
                    col: str(idx),
                    "receita_concluida": round(float(r["receita"]), 2),
                    "participacao_pct": round(float(r["receita"]) / rev * 100, 1) if rev > 0 else 0.0,
                    "pedidos_concluidos": int(r["pedidos_ok"]),
                    "pedidos_cancelados": int(r["pedidos_cancelados"]),
                    "unidades_vendidas": int(r["qtd"]),
                    "taxa_cancelamento_pct": round(float(r["taxa_cancelamento_pct"]), 1),
                }
            )
        return out

    monthly = summarize("mes", limit=24)
    monthly.sort(key=lambda x: x["mes"])

    top_clients = []
    if not valid.empty:
        cg = (
            valid.groupby("cliente_id", as_index=False)
            .agg(receita=("receita", "sum"), pedidos=("pedido_id", "nunique"), qtd=("quantidade", "sum"))
            .sort_values("receita", ascending=False)
            .head(8)
        )
        top_clients = [
            {
                "cliente_id": str(r["cliente_id"]),
                "receita": round(float(r["receita"]), 2),
                "pedidos": int(r["pedidos"]),
                "unidades": int(r["qtd"]),
            }
            for _, r in cg.iterrows()
        ]

    dates = df["data"].dropna()
    date_range = {
        "inicio": dates.min().strftime("%Y-%m-%d") if not dates.empty else None,
        "fim": dates.max().strftime("%Y-%m-%d") if not dates.empty else None,
    }

    return {
        "filtros_ativos": {k: v for k, v in (active_filters or {}).items() if v and v != "todos"},
        "periodo": date_range,
        "kpis": {
            "receita_total_concluida": round(rev, 2),
            "pedidos_concluidos": orders,
            "pedidos_cancelados": cancelled_orders,
            "pedidos_totais": total_all,
            "receita_perdida_cancelamentos": round(lost_rev, 2),
            "produtos_vendidos": items,
            "clientes_unicos": clients,
            "ticket_medio": round(ticket, 2),
            "taxa_cancelamento_pct": round(cancel_rate, 1),
        },
        "por_mes": monthly,
        "por_categoria": summarize("categoria", limit=20),
        "por_canal": summarize("canal", limit=20),
        "por_cidade": summarize("cidade", limit=20),
        "top_produtos": summarize("produto", limit=15),
        "top_clientes": top_clients,
    }


def _http_json(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: int = 45) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        try:
            err_json = json.loads(err_body)
            msg = err_json.get("error", {})
            if isinstance(msg, dict):
                msg = msg.get("message") or err_body
        except Exception:
            msg = err_body
        raise RuntimeError(f"Erro HTTP {exc.code}: {msg[:300]}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Falha de conexão com o provedor LLM: {exc.reason}") from exc


def _call_gemini(system_prompt: str, history: list[dict[str, str]], message: str, model: str, api_key: str) -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    contents = []
    for h in history[-8:]:
        role = "model" if h.get("role") == "assistant" else "user"
        text = str(h.get("content", "")).strip()
        if text:
            contents.append({"role": role, "parts": [{"text": text}]})
    contents.append({"role": "user", "parts": [{"text": message}]})

    payload = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": contents,
        "generationConfig": {"temperature": 0.25, "maxOutputTokens": 900},
    }
    data = _http_json(url, payload, {"Content-Type": "application/json"})
    candidates = data.get("candidates") or []
    if not candidates:
        raise RuntimeError("O Gemini não retornou uma resposta.")
    parts = candidates[0].get("content", {}).get("parts") or []
    return "".join(p.get("text", "") for p in parts).strip()


def _call_openai_compat(
    base_url: str,
    system_prompt: str,
    history: list[dict[str, str]],
    message: str,
    model: str,
    api_key: str,
) -> str:
    msgs = [{"role": "system", "content": system_prompt}]
    for h in history[-8:]:
        role = "assistant" if h.get("role") == "assistant" else "user"
        text = str(h.get("content", "")).strip()
        if text:
            msgs.append({"role": role, "content": text})
    msgs.append({"role": "user", "content": message})

    payload = {
        "model": model,
        "messages": msgs,
        "temperature": 0.25,
        "max_tokens": 900,
    }
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    data = _http_json(base_url, payload, headers)
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError("O provedor LLM não retornou uma resposta.")
    return str(choices[0].get("message", {}).get("content", "")).strip()


def _call_ollama(system_prompt: str, history: list[dict[str, str]], message: str, model: str, host: str) -> str:
    url = f"{host.rstrip('/')}/api/chat"
    msgs = [{"role": "system", "content": system_prompt}]
    for h in history[-8:]:
        role = "assistant" if h.get("role") == "assistant" else "user"
        text = str(h.get("content", "")).strip()
        if text:
            msgs.append({"role": role, "content": text})
    msgs.append({"role": "user", "content": message})

    payload = {"model": model, "messages": msgs, "stream": False}
    data = _http_json(url, payload, {"Content-Type": "application/json"}, timeout=90)
    return str(data.get("message", {}).get("content", "")).strip()


def _system_prompt(context: dict[str, Any]) -> str:
    ctx_json = json.dumps(context, ensure_ascii=False, indent=2)
    return (
        "Você é o DataPilot Copilot, um analista de dados sênior integrado a um painel de vendas.\n"
        "Responda sempre em português do Brasil, de forma clara, objetiva e profissional.\n"
        "Regras obrigatórias:\n"
        "1. Baseie TODAS as afirmações exclusivamente nos dados JSON abaixo. Nunca invente números.\n"
        "2. Formate valores monetários em reais (ex: R$ 12.345,67) e percentuais com vírgula (ex: 41,0%).\n"
        "3. Use Markdown leve (negrito, listas curtas e tabelas compactas quando ajudar a comparar).\n"
        "4. Se a pergunta não puder ser respondida com os dados disponíveis, diga claramente o que falta.\n"
        "5. Quando relevante, traga 1 insight prático ou recomendação curta ao final.\n\n"
        f"DADOS ATUAIS DO PAINEL (JSON):\n```json\n{ctx_json}\n```"
    )


def _local_answer(df: pd.DataFrame, context: dict[str, Any], message: str) -> dict[str, Any]:
    """Motor analítico determinístico local (pandas + metrics.py) sem depender de API externa."""
    q = _norm(message)
    k = context["kpis"]
    valid = metrics.completed_orders(df)
    cancelled = df[df["status"] == "cancelado"]

    if df.empty:
        return {
            "reply": "Não há registros no recorte atual de filtros. Clique em **Limpar** nos filtros para voltar a analisar toda a base.",
            "table": None,
        }

    # 1. Pedido específico (ex: PED-0010)
    ped_match = re.search(r"ped[-_\s]?(\d+)", q)
    if ped_match:
        num = ped_match.group(1).zfill(4)
        ped_id = f"PED-{num}"
        sub = df[df["pedido_id"].str.upper() == ped_id]
        if sub.empty:
            return {"reply": f"Não encontrei o pedido **`{ped_id}`** no recorte atual.", "table": None}
        r = sub.iloc[0]
        dt = r["data"].strftime("%d/%m/%Y") if pd.notna(r["data"]) else "—"
        st = "Concluído ✅" if r["status"] == "concluido" else "Cancelado ❌"
        return {
            "reply": (
                f"### Pedido `{r['pedido_id']}`\n"
                f"- **Data:** {dt}\n"
                f"- **Produto:** {r['produto']} ({r['categoria']})\n"
                f"- **Cliente:** `{r['cliente_id']}` · {r['cidade']}\n"
                f"- **Canal:** {r['canal']}\n"
                f"- **Quantidade:** {int(r['quantidade'])} × {_fmt_brl(float(r['preco_unitario']))}\n"
                f"- **Receita:** **{_fmt_brl(float(r['receita']))}**\n"
                f"- **Status:** {st}"
            ),
            "table": None,
        }

    # 2. Cliente específico (ex: CLI-049)
    cli_match = re.search(r"cli[-_\s]?(\d+)", q)
    if cli_match:
        num = cli_match.group(1).zfill(3)
        cli_id = f"CLI-{num}"
        sub = df[df["cliente_id"].str.upper() == cli_id]
        if sub.empty:
            return {"reply": f"Não encontrei compras para o cliente **`{cli_id}`** no recorte atual.", "table": None}
        ok = sub[sub["status"] == "concluido"]
        ca = sub[sub["status"] == "cancelado"]
        return {
            "reply": (
                f"### Cliente `{cli_id}`\n"
                f"- **Pedidos totais:** {sub['pedido_id'].nunique()} ({ok['pedido_id'].nunique()} concluídos · {ca['pedido_id'].nunique()} cancelados)\n"
                f"- **Receita concluída:** **{_fmt_brl(float(ok['receita'].sum()))}**\n"
                f"- **Unidades compradas:** {int(ok['quantidade'].sum())}\n"
                f"- **Cidades registradas:** {', '.join(sorted(sub['cidade'].unique()))}"
            ),
            "table": None,
        }

    # 3. Entidade específica (categoria, cidade ou canal mencionado na pergunta)
    for col, label_col in [("categoria", "Categoria"), ("cidade", "Cidade"), ("canal", "Canal")]:
        for val in df[col].dropna().unique():
            val_norm = _norm(val)
            if len(val_norm) >= 4 and val_norm in q:
                sub = df[df[col] == val]
                ok = sub[sub["status"] == "concluido"]
                ca = sub[sub["status"] == "cancelado"]
                rev_v = float(ok["receita"].sum())
                share = (rev_v / k["receita_total_concluida"] * 100) if k["receita_total_concluida"] > 0 else 0.0
                rate = float(metrics.cancellation_fee(sub))
                top_p = (
                    ok.groupby("produto")["receita"].sum().sort_values(ascending=False).head(3)
                    if not ok.empty
                    else pd.Series(dtype=float)
                )
                top_lines = "\n".join(f"  - {p}: {_fmt_brl(float(v))}" for p, v in top_p.items())
                return {
                    "reply": (
                        f"### {label_col}: **{val}**\n"
                        f"- **Receita concluída:** **{_fmt_brl(rev_v)}** ({_fmt_pct(share)} do total)\n"
                        f"- **Pedidos concluídos:** {ok['pedido_id'].nunique()} · **Cancelados:** {ca['pedido_id'].nunique()} ({_fmt_pct(rate)})\n"
                        f"- **Ticket médio:** {_fmt_brl(float(metrics.average_ticket_value(sub)))}\n"
                        + (f"- **Principais produtos:**\n{top_lines}" if top_lines else "")
                    ),
                    "table": None,
                }

    # 4. Mês específico mencionado
    for m_num, names in MONTH_PT.items():
        if any(re.search(rf"\b{re.escape(n)}\b", q) for n in names):
            m_str = f"{m_num:02d}"
            sub_m = [x for x in context["por_mes"] if x["mes"].endswith(f"-{m_str}")]
            if sub_m:
                item = sub_m[0]
                return {
                    "reply": (
                        f"### Desempenho em **{_fmt_mes(item['mes'])}**\n"
                        f"- **Receita concluída:** **{_fmt_brl(item['receita_concluida'])}** ({_fmt_pct(item['participacao_pct'])} do total)\n"
                        f"- **Pedidos concluídos:** {item['pedidos_concluidos']}\n"
                        f"- **Pedidos cancelados:** {item['pedidos_cancelados']} ({_fmt_pct(item['taxa_cancelamento_pct'])})\n"
                        f"- **Unidades vendidas:** {item['unidades_vendidas']}"
                    ),
                    "table": None,
                }

    # 5. Cancelamentos
    if any(w in q for w in ("cancel", "perd", "estorno")):
        by_cat = sorted(context["por_categoria"], key=lambda x: x["taxa_cancelamento_pct"], reverse=True)
        by_ch = sorted(context["por_canal"], key=lambda x: x["taxa_cancelamento_pct"], reverse=True)
        by_city = sorted(context["por_cidade"], key=lambda x: x["taxa_cancelamento_pct"], reverse=True)
        by_mes = sorted(context["por_mes"], key=lambda x: x["taxa_cancelamento_pct"], reverse=True)

        lines = [
            f"### Análise de Cancelamentos",
            f"No recorte atual há **{_fmt_int(k['pedidos_cancelados'])} pedidos cancelados** de **{_fmt_int(k['pedidos_totais'])}** (**{_fmt_pct(k['taxa_cancelamento_pct'])}**), representando **{_fmt_brl(k['receita_perdida_cancelamentos'])}** em receita perdida.",
            "",
        ]
        if by_cat:
            lines.append(f"- **Categoria com maior taxa:** {by_cat[0]['categoria']} ({_fmt_pct(by_cat[0]['taxa_cancelamento_pct'])}, {by_cat[0]['pedidos_cancelados']} cancelados)")
        if by_ch:
            lines.append(f"- **Canal com maior taxa:** {by_ch[0]['canal']} ({_fmt_pct(by_ch[0]['taxa_cancelamento_pct'])}, {by_ch[0]['pedidos_cancelados']} cancelados)")
        if by_city:
            lines.append(f"- **Cidade com maior taxa:** {by_city[0]['cidade']} ({_fmt_pct(by_city[0]['taxa_cancelamento_pct'])}, {by_city[0]['pedidos_cancelados']} cancelados)")
        if by_mes:
            lines.append(f"- **Mês mais crítico:** {_fmt_mes(by_mes[0]['mes'])} ({_fmt_pct(by_mes[0]['taxa_cancelamento_pct'])}, {by_mes[0]['pedidos_cancelados']} cancelados)")

        rows = [
            [x["categoria"], _fmt_int(x["pedidos_cancelados"]), _fmt_pct(x["taxa_cancelamento_pct"])]
            for x in by_cat[:5]
        ]
        return {
            "reply": "\n".join(lines),
            "table": {"headers": ["Categoria", "Cancelados", "Taxa"], "rows": rows},
        }

    # 6. Top clientes
    if any(w in q for w in ("cliente", "comprador", "fidelidade")):
        top_c = context["top_clientes"][:5]
        rows = [[c["cliente_id"], _fmt_int(c["pedidos"]), _fmt_int(c["unidades"]), _fmt_brl(c["receita"])] for c in top_c]
        lead = top_c[0] if top_c else None
        msg = f"Há **{_fmt_int(k['clientes_unicos'])} clientes únicos** com pedidos concluídos."
        if lead:
            msg += f" O maior comprador é **`{lead['cliente_id']}`**, com **{_fmt_brl(lead['receita'])}** em {lead['pedidos']} pedido(s)."
        return {
            "reply": msg,
            "table": {"headers": ["Cliente", "Pedidos", "Unidades", "Receita"], "rows": rows},
        }

    # 7. Produtos
    if any(w in q for w in ("produto", "item", "itens", "vendeu mais", "mais vendido", "campe")):
        limit = 5
        m_num = re.search(r"\b(\d{1,2})\b", q)
        if m_num:
            limit = min(15, max(1, int(m_num.group(1))))
        if any(w in q for w in ("pior", "menos", "menor")):
            prods = sorted(context["top_produtos"], key=lambda x: x["receita"])[:limit]
            title = f"Os **{len(prods)} produtos** com menor faturamento concluído:"
        else:
            prods = context["top_produtos"][:limit]
            title = f"Os **{len(prods)} produtos** que mais faturaram (total de **{_fmt_int(k['produtos_vendidos'])} unidades** vendidas):"
        rows = [[p["produto"], _fmt_int(p["unidades_vendidas"]), _fmt_brl(p["receita_concluida"]), _fmt_pct(p["participacao_pct"])] for p in prods]
        return {
            "reply": title,
            "table": {"headers": ["Produto", "Un.", "Receita", "Part."], "rows": rows},
        }

    # 8. Canais
    if any(w in q for w in ("canal", "canais", "marketplace", "aplicativo", "loja", "site")):
        chs = context["por_canal"]
        rows = [[c["canal"].capitalize(), _fmt_int(c["pedidos_concluidos"]), _fmt_brl(c["receita_concluida"]), _fmt_pct(c["participacao_pct"]), _fmt_pct(c["taxa_cancelamento_pct"])] for c in chs]
        lead = chs[0] if chs else None
        msg = "Comparativo de receita concluída por **canal**:"
        if lead:
            msg = f"O canal líder é **{lead['canal'].capitalize()}** (**{_fmt_brl(lead['receita_concluida'])}**, {_fmt_pct(lead['participacao_pct'])} da receita)."
        return {
            "reply": msg,
            "table": {"headers": ["Canal", "Concluídos", "Receita", "Part.", "Cancel."], "rows": rows},
        }

    # 9. Categorias
    if "categoria" in q:
        cats = context["por_categoria"]
        rows = [[c["categoria"], _fmt_int(c["pedidos_concluidos"]), _fmt_brl(c["receita_concluida"]), _fmt_pct(c["participacao_pct"])] for c in cats]
        lead = cats[0] if cats else None
        msg = f"A categoria líder é **{lead['categoria']}** com **{_fmt_brl(lead['receita_concluida'])}** ({_fmt_pct(lead['participacao_pct'])})." if lead else "Resumo por categoria:"
        return {
            "reply": msg,
            "table": {"headers": ["Categoria", "Pedidos", "Receita", "Part."], "rows": rows},
        }

    # 10. Cidades
    if any(w in q for w in ("cidade", "regiao", "estado", "local")):
        cities = context["por_cidade"][:8]
        rows = [[c["cidade"], _fmt_int(c["pedidos_concluidos"]), _fmt_brl(c["receita_concluida"]), _fmt_pct(c["participacao_pct"])] for c in cities]
        lead = cities[0] if cities else None
        msg = f"A cidade com maior faturamento é **{lead['cidade']}** (**{_fmt_brl(lead['receita_concluida'])}**, {_fmt_pct(lead['participacao_pct'])})." if lead else "Resumo por cidade:"
        return {
            "reply": msg,
            "table": {"headers": ["Cidade", "Pedidos", "Receita", "Part."], "rows": rows},
        }

    # 11. Meses / melhor ou pior mês
    if any(w in q for w in ("mes", "meses", "mensal", "sazonal", "melhor", "pior")):
        months = context["por_mes"]
        if not months:
            return {"reply": "Não há receita concluída por mês no recorte atual.", "table": None}
        best = max(months, key=lambda x: x["receita_concluida"])
        worst = min(months, key=lambda x: x["receita_concluida"])
        rows = [[_fmt_mes(m["mes"]), _fmt_int(m["pedidos_concluidos"]), _fmt_brl(m["receita_concluida"]), _fmt_pct(m["taxa_cancelamento_pct"])] for m in months]
        return {
            "reply": (
                f"- **Melhor mês:** {_fmt_mes(best['mes'])} com **{_fmt_brl(best['receita_concluida'])}** ({best['pedidos_concluidos']} pedidos concluídos)\n"
                f"- **Menor mês:** {_fmt_mes(worst['mes'])} com **{_fmt_brl(worst['receita_concluida'])}** ({worst['pedidos_concluidos']} pedidos concluídos)"
            ),
            "table": {"headers": ["Mês", "Concluídos", "Receita", "Cancel."], "rows": rows},
        }

    # 12. Ticket médio
    if "ticket" in q:
        return {
            "reply": (
                f"O **ticket médio** dos pedidos concluídos é **{_fmt_brl(k['ticket_medio'])}** "
                f"({_fmt_brl(k['receita_total_concluida'])} ÷ {_fmt_int(k['pedidos_concluidos'])} pedidos concluídos)."
            ),
            "table": None,
        }

    # 13. Resumo executivo (padrão ou explícito)
    best_m = max(context["por_mes"], key=lambda x: x["receita_concluida"]) if context["por_mes"] else None
    top_cat = context["por_categoria"][0] if context["por_categoria"] else None
    top_ch = context["por_canal"][0] if context["por_canal"] else None
    top_city = context["por_cidade"][0] if context["por_cidade"] else None

    intro = (
        "### Resumo Executivo dos Dados\n"
        if any(w in q for w in ("resumo", "geral", "receita", "faturamento", "total", "oi", "ola", "ajuda", "kpi"))
        else "Aqui está o panorama atual dos dados *(configure uma chave **Gemini**, **Groq** ou **OpenAI** em **Configurar LLM** para perguntas livres com raciocínio avançado)*:\n\n"
    )

    lines = [
        intro,
        f"- **Receita total concluída:** **{_fmt_brl(k['receita_total_concluida'])}**",
        f"- **Pedidos:** **{_fmt_int(k['pedidos_concluidos'])}** concluídos · **{_fmt_int(k['pedidos_cancelados'])}** cancelados (**{_fmt_pct(k['taxa_cancelamento_pct'])}**)",
        f"- **Ticket médio:** **{_fmt_brl(k['ticket_medio'])}** · **Clientes únicos:** {_fmt_int(k['clientes_unicos'])} · **Unidades:** {_fmt_int(k['produtos_vendidos'])}",
    ]
    if best_m:
        lines.append(f"- **Melhor mês:** {_fmt_mes(best_m['mes'])} ({_fmt_brl(best_m['receita_concluida'])})")
    if top_cat:
        lines.append(f"- **Categoria líder:** {top_cat['categoria']} ({_fmt_pct(top_cat['participacao_pct'])})")
    if top_ch:
        lines.append(f"- **Canal principal:** {top_ch['canal'].capitalize()} ({_fmt_pct(top_ch['participacao_pct'])})")
    if top_city:
        lines.append(f"- **Cidade destaque:** {top_city['cidade']} ({_fmt_brl(top_city['receita_concluida'])})")
    if k["taxa_cancelamento_pct"] >= 30:
        lines.append(
            f"\n> **Atenção:** a taxa de cancelamento está elevada (**{_fmt_pct(k['taxa_cancelamento_pct'])}**), somando **{_fmt_brl(k['receita_perdida_cancelamentos'])}** perdidos. Pergunte *\"onde estão os maiores cancelamentos?\"* para investigar."
        )
    return {"reply": "\n".join(lines), "table": None}


def answer_question(
    df: pd.DataFrame,
    message: str,
    history: list[dict[str, str]] | None = None,
    active_filters: dict[str, str] | None = None,
    force_local: bool = False,
) -> dict[str, Any]:
    """Responde uma pergunta usando o LLM configurado ou o motor local pandas."""
    message = (message or "").strip()
    if not message:
        raise ValueError("Digite uma pergunta antes de enviar.")

    context = build_data_context(df, active_filters)
    status = get_llm_status()
    active = "local" if force_local else status["active"]

    if active == "local":
        local = _local_answer(df, context, message)
        return {
            "reply": local["reply"],
            "table": local.get("table"),
            "provider": "local",
            "provider_label": "Modo Local (Pandas)",
            "model": "metrics.py",
            "fallback_used": False,
        }

    dotenv = load_dotenv()
    cfg = PROVIDERS[active]
    model = status["active_model"] or cfg["default_model"]
    sys_prompt = _system_prompt(context)
    hist = history or []

    try:
        if active == "gemini":
            key = get_provider_key("gemini", dotenv)
            reply = _call_gemini(sys_prompt, hist, message, model, key)
        elif active == "ollama":
            host = get_provider_key("ollama", dotenv) or cfg["default_host"]
            reply = _call_ollama(sys_prompt, hist, message, model, host)
        else:
            key = get_provider_key(active, dotenv)
            reply = _call_openai_compat(cfg["base_url"], sys_prompt, hist, message, model, key)

        return {
            "reply": reply,
            "table": None,
            "provider": active,
            "provider_label": cfg["label"],
            "model": model,
            "fallback_used": False,
        }
    except Exception as exc:
        local = _local_answer(df, context, message)
        return {
            "reply": (
                f"> *Aviso:* não consegui consultar **{cfg['label']}** (`{exc}`). "
                f"Respondendo com o motor local:\n\n{local['reply']}"
            ),
            "table": local.get("table"),
            "provider": "local",
            "provider_label": f"Fallback Local ({cfg['label']} indisponível)",
            "model": "metrics.py",
            "fallback_used": True,
            "llm_error": str(exc),
        }
