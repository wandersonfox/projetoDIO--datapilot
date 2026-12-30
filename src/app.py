"""Interface Web interativa para o projeto DataPilot.

Uso:
    uv run src/app.py
    python src/app.py --port 8501 --no-browser
"""

from __future__ import annotations

import argparse
import io
import json
import mimetypes
import os
import subprocess
import sys
import threading
import webbrowser
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BASE_DIR / "src"
WEB_DIR = BASE_DIR / "web"
RAW_CSV = BASE_DIR / "data" / "sales.csv"
CLEAN_CSV = BASE_DIR / "data_processed" / "sales_clean.csv"
PREPROCESS_SCRIPT = SRC_DIR / "preprocess.py"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import chat_agent  # noqa: E402
import metrics  # noqa: E402

REQUIRED_RAW_COLUMNS = {
    "pedido_id",
    "data",
    "produto",
    "categoria",
    "cliente_id",
    "cidade",
    "canal",
    "quantidade",
    "preco_unitario",
    "status",
}

_DATA_LOCK = threading.Lock()
_LAST_LOG: dict[str, Any] = {
    "timestamp": None,
    "returncode": None,
    "output": "Nenhuma execução realizada nesta sessão ainda.",
}


def run_preprocess_pipeline() -> dict[str, Any]:
    """Executa src/preprocess.py no diretório raiz do projeto."""
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"

    proc = subprocess.run(
        [sys.executable, str(PREPROCESS_SCRIPT)],
        cwd=str(BASE_DIR),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        timeout=60,
    )
    output_parts = [p for p in [proc.stdout.strip(), proc.stderr.strip()] if p]
    result = {
        "ok": proc.returncode == 0,
        "returncode": proc.returncode,
        "timestamp": datetime.now().strftime("%d/%m/%Y %H:%M:%S"),
        "output": "\n".join(output_parts) or "(Sem saída de console)",
    }
    with _DATA_LOCK:
        _LAST_LOG.update(
            {
                "timestamp": result["timestamp"],
                "returncode": result["returncode"],
                "output": result["output"],
            }
        )
    return result


def load_clean_df() -> pd.DataFrame:
    """Carrega o CSV limpo, executando o pré-processamento se necessário."""
    if not CLEAN_CSV.exists():
        if not RAW_CSV.exists():
            raise FileNotFoundError(
                "Arquivo data/sales.csv não encontrado. Importe um CSV na aba Pipeline ETL."
            )
        res = run_preprocess_pipeline()
        if not res["ok"]:
            raise RuntimeError(f"Erro ao executar pré-processamento: {res['output']}")

    df = pd.read_csv(CLEAN_CSV, sep=";", decimal=",")
    df["data"] = pd.to_datetime(df["data"], errors="coerce")
    df["mes"] = df["mes"].astype(str)
    df["status"] = df["status"].astype(str).str.strip().str.lower()
    df["receita"] = pd.to_numeric(df["receita"], errors="coerce").fillna(0.0)
    df["quantidade"] = pd.to_numeric(df["quantidade"], errors="coerce").fillna(0).astype(int)
    df["preco_unitario"] = pd.to_numeric(df["preco_unitario"], errors="coerce").fillna(0.0)
    return df


def apply_filters(df: pd.DataFrame, params: dict[str, list[str]]) -> pd.DataFrame:
    """Aplica filtros vindos da query string."""
    filtered = df.copy()

    def get_val(name: str) -> str:
        vals = params.get(name, [""])
        return vals[0].strip() if vals else ""

    for col in ("mes", "categoria", "canal", "cidade", "status"):
        val = get_val(col)
        if val and val.lower() != "todos":
            filtered = filtered[filtered[col].astype(str) == val]

    query = get_val("q").lower()
    if query:
        mask = (
            filtered["pedido_id"].astype(str).str.lower().str.contains(query, regex=False)
            | filtered["produto"].astype(str).str.lower().str.contains(query, regex=False)
            | filtered["categoria"].astype(str).str.lower().str.contains(query, regex=False)
            | filtered["cliente_id"].astype(str).str.lower().str.contains(query, regex=False)
            | filtered["cidade"].astype(str).str.lower().str.contains(query, regex=False)
            | filtered["canal"].astype(str).str.lower().str.contains(query, regex=False)
        )
        filtered = filtered[mask]

    return filtered


def file_meta(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"exists": False, "path": str(path.relative_to(BASE_DIR)), "size_kb": 0, "updated_at": None}
    stat = path.stat()
    return {
        "exists": True,
        "path": str(path.relative_to(BASE_DIR)).replace("\\", "/"),
        "size_kb": round(stat.st_size / 1024, 1),
        "updated_at": datetime.fromtimestamp(stat.st_mtime).strftime("%d/%m/%Y %H:%M:%S"),
    }


def build_dashboard_payload(params: dict[str, list[str]]) -> dict[str, Any]:
    full_df = load_clean_df()
    df = apply_filters(full_df, params)
    valid_df = metrics.completed_orders(df)

    # KPIs usando diretamente src/metrics.py
    rev = float(metrics.total_revenue(df))
    orders = int(metrics.total_orders(df))
    items = int(metrics.products_sold(df))
    clients = int(metrics.unique_clients(df))
    ticket = float(metrics.average_ticket_value(df))
    cancel_rate = float(metrics.cancellation_fee(df))

    total_all_orders = int(df["pedido_id"].nunique())
    cancelled_orders = int(df.loc[df["status"] == "cancelado", "pedido_id"].nunique())
    lost_revenue = float(df.loc[df["status"] == "cancelado", "receita"].sum())

    # Receita mensal (a partir de src/metrics.py) + contagem de pedidos por mês
    monthly_df = metrics.monthly_revenue(df)
    all_months_count = df.groupby("mes")["pedido_id"].nunique().to_dict()
    valid_months_count = valid_df.groupby("mes")["pedido_id"].nunique().to_dict()
    cancel_months_count = (
        df[df["status"] == "cancelado"].groupby("mes")["pedido_id"].nunique().to_dict()
    )
    monthly_series = [
        {
            "mes": str(row["mes"]),
            "receita": round(float(row["receita"]), 2),
            "pedidos_concluidos": int(valid_months_count.get(row["mes"], 0)),
            "pedidos_cancelados": int(cancel_months_count.get(row["mes"], 0)),
            "pedidos_total": int(all_months_count.get(row["mes"], 0)),
        }
        for _, row in monthly_df.iterrows()
    ]

    # Quebras analíticas
    def group_breakdown(col: str, limit: int | None = None) -> list[dict[str, Any]]:
        if valid_df.empty:
            return []
        grp = (
            valid_df.groupby(col, as_index=False)
            .agg(
                receita=("receita", "sum"),
                quantidade=("quantidade", "sum"),
                pedidos=("pedido_id", "nunique"),
            )
            .sort_values("receita", ascending=False)
        )
        if limit:
            grp = grp.head(limit)
        return [
            {
                "label": str(row[col]),
                "receita": round(float(row["receita"]), 2),
                "quantidade": int(row["quantidade"]),
                "pedidos": int(row["pedidos"]),
                "pct": round((float(row["receita"]) / rev * 100), 1) if rev > 0 else 0.0,
            }
            for _, row in grp.iterrows()
        ]

    # Top produtos (com preço médio)
    top_products = group_breakdown("produto", limit=10)
    by_category = group_breakdown("categoria")
    by_channel = group_breakdown("canal")
    by_city = group_breakdown("cidade")

    # Insights rápidos automáticos
    best_month = max(monthly_series, key=lambda x: x["receita"]) if monthly_series else None
    top_cat = by_category[0] if by_category else None
    top_ch = by_channel[0] if by_channel else None
    top_city = by_city[0] if by_city else None

    # Tabela paginada e ordenável
    sort_col = (params.get("sort", ["data"])[0] or "data").strip()
    sort_dir = (params.get("dir", ["desc"])[0] or "desc").strip().lower()
    allowed_sort = {
        "pedido_id",
        "data",
        "produto",
        "categoria",
        "cliente_id",
        "cidade",
        "canal",
        "quantidade",
        "preco_unitario",
        "status",
        "receita",
    }
    if sort_col not in allowed_sort:
        sort_col = "data"
    ascending = sort_dir == "asc"

    try:
        page = max(1, int(params.get("page", ["1"])[0]))
    except ValueError:
        page = 1
    try:
        page_size = min(100, max(5, int(params.get("page_size", ["12"])[0])))
    except ValueError:
        page_size = 12

    sorted_df = df.sort_values(by=sort_col, ascending=ascending, na_position="last")
    total_rows = int(len(sorted_df))
    total_pages = max(1, (total_rows + page_size - 1) // page_size)
    page = min(page, total_pages)
    start = (page - 1) * page_size
    slice_df = sorted_df.iloc[start : start + page_size]

    rows = [
        {
            "pedido_id": str(r["pedido_id"]),
            "data": r["data"].strftime("%Y-%m-%d") if pd.notna(r["data"]) else "",
            "produto": str(r["produto"]),
            "categoria": str(r["categoria"]),
            "cliente_id": str(r["cliente_id"]),
            "cidade": str(r["cidade"]),
            "canal": str(r["canal"]),
            "quantidade": int(r["quantidade"]),
            "preco_unitario": round(float(r["preco_unitario"]), 2),
            "status": str(r["status"]),
            "mes": str(r["mes"]),
            "receita": round(float(r["receita"]), 2),
        }
        for _, r in slice_df.iterrows()
    ]

    # Opções de filtro (baseadas no dataset completo)
    filter_options = {
        "mes": sorted(full_df["mes"].dropna().astype(str).unique().tolist()),
        "categoria": sorted(full_df["categoria"].dropna().astype(str).unique().tolist()),
        "canal": sorted(full_df["canal"].dropna().astype(str).unique().tolist()),
        "cidade": sorted(full_df["cidade"].dropna().astype(str).unique().tolist()),
        "status": sorted(full_df["status"].dropna().astype(str).unique().tolist()),
    }

    # Resumo ETL / Qualidade
    raw_info = file_meta(RAW_CSV)
    clean_info = file_meta(CLEAN_CSV)
    raw_rows = None
    raw_duplicates = None
    if RAW_CSV.exists():
        try:
            raw_preview = pd.read_csv(RAW_CSV)
            raw_rows = int(len(raw_preview))
            raw_duplicates = int(raw_preview.duplicated().sum())
        except Exception:
            pass

    return {
        "kpis": {
            "total_revenue": round(rev, 2),
            "total_orders": orders,
            "products_sold": items,
            "unique_clients": clients,
            "average_ticket": round(ticket, 2),
            "cancellation_fee": round(cancel_rate, 1),
            "total_all_orders": total_all_orders,
            "cancelled_orders": cancelled_orders,
            "lost_revenue": round(lost_revenue, 2),
            "total_rows_filtered": total_rows,
            "total_rows_dataset": int(len(full_df)),
        },
        "charts": {
            "monthly": monthly_series,
            "by_category": by_category,
            "by_channel": by_channel,
            "by_city": by_city,
            "top_products": top_products,
        },
        "insights": {
            "best_month": best_month,
            "top_category": top_cat,
            "top_channel": top_ch,
            "top_city": top_city,
        },
        "table": {
            "rows": rows,
            "page": page,
            "page_size": page_size,
            "total_rows": total_rows,
            "total_pages": total_pages,
            "sort": sort_col,
            "dir": sort_dir,
        },
        "filters": filter_options,
        "pipeline": {
            "raw": {**raw_info, "rows": raw_rows, "duplicates": raw_duplicates},
            "clean": {
                **clean_info,
                "rows": int(len(full_df)),
                "columns": full_df.columns.tolist(),
                "nulls": int(full_df.isna().sum().sum()),
            },
            "last_log": dict(_LAST_LOG),
        },
    }


class DataPilotHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Log mais limpo no terminal
        if "/api/" in (args[0] if args else ""):
            print(f"[DataPilot] {args[0]} -> {args[1]}")

    def _send_json(self, data: Any, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, file_path: Path) -> None:
        if not file_path.exists() or not file_path.is_file():
            self._send_json({"error": "Arquivo não encontrado."}, HTTPStatus.NOT_FOUND)
            return
        content = file_path.read_bytes()
        mime, _ = mimetypes.guess_type(str(file_path))
        content_type = mime or "application/octet-stream"
        if content_type.startswith("text/") or content_type == "application/javascript":
            content_type += "; charset=utf-8"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path
        params = parse_qs(parsed.query)

        if path in ("/", "/index.html"):
            self._send_file(WEB_DIR / "index.html")
            return

        if path == "/api/dashboard":
            try:
                self._send_json(build_dashboard_payload(params))
            except Exception as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        if path == "/api/chat/status":
            try:
                self._send_json(chat_agent.get_llm_status())
            except Exception as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        if path == "/api/export":
            try:
                df = apply_filters(load_clean_df(), params)
                csv_bytes = df.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/csv; charset=utf-8")
                self.send_header(
                    "Content-Disposition", 'attachment; filename="sales_clean_filtrado.csv"'
                )
                self.send_header("Content-Length", str(len(csv_bytes)))
                self.end_headers()
                self.wfile.write(csv_bytes)
            except Exception as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        # Arquivos estáticos dentro de web/
        safe_rel = path.lstrip("/")
        candidate = (WEB_DIR / safe_rel).resolve()
        if str(candidate).startswith(str(WEB_DIR.resolve())) and candidate.is_file():
            self._send_file(candidate)
            return

        self._send_json({"error": "Rota não encontrada."}, HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/api/chat/config":
            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
                status = chat_agent.save_llm_config(
                    provider=payload.get("provider", "auto"),
                    api_key=payload.get("api_key"),
                    model=payload.get("model"),
                )
                self._send_json({"ok": True, "status": status})
            except ValueError as exc:
                self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        if path == "/api/chat":
            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
                message = str(payload.get("message", "")).strip()
                history = payload.get("history") if isinstance(payload.get("history"), list) else []
                raw_filters = payload.get("filters") if isinstance(payload.get("filters"), dict) else {}
                params = {k: [str(v)] for k, v in raw_filters.items() if v is not None}

                df = apply_filters(load_clean_df(), params)
                result = chat_agent.answer_question(
                    df=df,
                    message=message,
                    history=history,
                    active_filters={k: str(v) for k, v in raw_filters.items() if v is not None},
                    force_local=bool(payload.get("force_local", False)),
                )
                self._send_json({"ok": True, **result})
            except ValueError as exc:
                self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        if path == "/api/preprocess":
            try:
                result = run_preprocess_pipeline()
                status = HTTPStatus.OK if result["ok"] else HTTPStatus.INTERNAL_SERVER_ERROR
                self._send_json(result, status)
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        if path == "/api/upload":
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 25 * 1024 * 1024:
                    self._send_json(
                        {"ok": False, "error": "Arquivo vazio ou maior que 25 MB."},
                        HTTPStatus.BAD_REQUEST,
                    )
                    return

                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                csv_text = payload.get("content", "")
                if not csv_text.strip():
                    self._send_json(
                        {"ok": False, "error": "Conteúdo CSV vazio."}, HTTPStatus.BAD_REQUEST
                    )
                    return

                # Valida cabeçalho e formato (tenta ',' e depois ';')
                df_test = pd.read_csv(io.StringIO(csv_text))
                if len(df_test.columns) <= 1 and ";" in csv_text.splitlines()[0]:
                    df_test = pd.read_csv(io.StringIO(csv_text), sep=";", decimal=",")

                missing = sorted(REQUIRED_RAW_COLUMNS - set(df_test.columns))
                if missing:
                    self._send_json(
                        {
                            "ok": False,
                            "error": f"Colunas obrigatórias ausentes: {', '.join(missing)}",
                        },
                        HTTPStatus.BAD_REQUEST,
                    )
                    return

                RAW_CSV.parent.mkdir(parents=True, exist_ok=True)
                # Salva sempre no padrão esperado por src/preprocess.py (vírgula e ponto decimal)
                df_test.to_csv(RAW_CSV, index=False)
                result = run_preprocess_pipeline()
                self._send_json(
                    {
                        "ok": result["ok"],
                        "rows": int(len(df_test)),
                        "filename": payload.get("filename", "sales.csv"),
                        "preprocess": result,
                    },
                    HTTPStatus.OK if result["ok"] else HTTPStatus.INTERNAL_SERVER_ERROR,
                )
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return

        self._send_json({"error": "Rota não encontrada."}, HTTPStatus.NOT_FOUND)


def main() -> None:
    parser = argparse.ArgumentParser(description="Servidor da UI do projeto DataPilot")
    parser.add_argument("--host", default="127.0.0.1", help="Endereço de bind (padrão: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8501, help="Porta HTTP (padrão: 8501)")
    parser.add_argument("--no-browser", action="store_true", help="Não abrir navegador automaticamente")
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), DataPilotHandler)
    url = f"http://{args.host}:{args.port}"
    print("=" * 48)
    print("  DataPilot UI iniciado!")
    print(f"  Acesse: {url}")
    print("  Pressione Ctrl+C para encerrar.")
    print("=" * 48)

    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[DataPilot] Servidor encerrado.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
