# DataPilot

Pipeline ETL, painel interativo de vendas e chat **"Converse com os Dados" (LLM)** em Python — sem dependências extras além do `pandas`.

![DataPilot — Converse com os Dados (Chat IA)](docs/datapilot-chat-ia.png)

---

## 1. O que o DataPilot faz e de onde vêm os dados

O **DataPilot** transforma uma base bruta de vendas em indicadores confiáveis, visualizações interativas e respostas em linguagem natural:

1. **Extração e Pré-processamento (`src/preprocess.py`):** lê o CSV bruto, converte datas inválidas com `errors="coerce"`, cria a coluna derivada `mes` (`YYYY-MM`), padroniza `status` (remove espaços e converte para minúsculas), remove linhas duplicadas, calcula `receita` (`quantidade * preco_unitario`) e exporta a base limpa no padrão brasileiro (`;` e `,`).
2. **Cálculo de Métricas (`src/metrics.py`):** concentra as regras de negócio para receita total, pedidos concluídos, unidades vendidas, clientes únicos, ticket médio, taxa de cancelamento e receita mensal.
3. **Interface Web (`src/app.py` + `web/index.html`):** oferece um dashboard local com **Visão Geral** (KPIs, insights e 6 gráficos SVG interativos), **Pedidos** (busca, ordenação, paginação e exportação CSV), **Pipeline ETL** (upload drag-and-drop, execução do script e log ao vivo) e **Chat IA**.
4. **Chat "Converse com os Dados" (`src/chat_agent.py`):** responde perguntas em português baseando-se exclusivamente nos números reais do recorte filtrado no painel.

### Origem dos dados
- **Base bruta:** `data/sales.csv` — dataset tabular de vendas com **500 registros** distribuídos ao longo de **2025** (`2025-01` a `2025-12`), contendo **10 colunas**:
  `pedido_id`, `data`, `produto`, `categoria`, `cliente_id`, `cidade`, `canal`, `quantidade`, `preco_unitario` e `status`.
- **Base processada:** `data_processed/sales_clean.csv` — gerada automaticamente por `src/preprocess.py`, com **12 colunas** (as 10 originais + `mes` e `receita`).
- **Novos arquivos:** você pode substituir `data/sales.csv` manualmente ou importar qualquer outro CSV compatível diretamente pela aba **Pipeline ETL** (com validação automática das colunas obrigatórias).

---

## 2. Como instalar, configurar o `.env` e rodar o app

### Pré-requisitos
- **Python 3.13+**
- **[`uv`](https://docs.astral.sh/uv/)** (recomendado para gerenciar a `.venv` e o `uv.lock`)

### Passo 1 — Instalar dependências
No PowerShell, dentro da pasta do projeto:

```powershell
uv sync
```

*(Esse comando cria/atualiza a `.venv` e instala o `pandas` e suas dependências conforme `pyproject.toml` e `uv.lock`.)*

### Passo 2 — Configurar o arquivo `.env` *(opcional)*
O chat já funciona imediatamente no **Modo Local (Pandas)** sem nenhuma chave de API. Se quiser ativar um LLM real, copie `.env.example` para `.env`:

```powershell
Copy-Item .env.example .env
```

Preencha **apenas** a chave do provedor desejado (o `.env` já está protegido pelo `.gitignore`):

```env
# Provedor: auto | local | gemini | groq | openai | openrouter | ollama
DATAPILOT_LLM_PROVIDER=auto
DATAPILOT_LLM_MODEL=

# Escolha um provedor:
GEMINI_API_KEY=
GROQ_API_KEY=
OPENAI_API_KEY=
OPENROUTER_API_KEY=

# Ou use um modelo local com Ollama:
OLLAMA_HOST=http://127.0.0.1:11434
```

> **Alternativa mais fácil:** você também pode configurar tudo pela própria interface em **Chat IA → Configurar LLM**. A chave é gravada no `.env` e nunca é exibida de volta na tela.

### Passo 3 — Executar o ETL *(opcional na primeira vez, o app também executa se faltar a base limpa)*

```powershell
uv run src/preprocess.py
```

### Passo 4 — Rodar o app

```powershell
uv run src/app.py
```

A interface abre automaticamente em **http://127.0.0.1:8501**.

<details>
<summary>Rodando sem o comando <code>uv</code></summary>

```powershell
.\.venv\Scripts\Activate.ps1
python src/preprocess.py
python src/app.py
```
</details>

---

## 3. Ferramentas que o modelo utiliza e arquitetura do Chat

> **Transparência técnica:** no estado atual, o `src/chat_agent.py` **não expõe *function calling* dinâmico** ao modelo. Em vez disso, o backend executa previamente as funções Python do projeto sobre o recorte filtrado e envia um **JSON exato e enxuto** no *system prompt* do LLM — garantindo respostas fundamentadas e sem alucinação de cálculos.

### Funções de métricas (`src/metrics.py`)
| Função | O que calcula |
| --- | --- |
| `completed_orders(df)` | Filtra apenas pedidos com `status == "concluido"`. |
| `total_revenue(df)` | Receita total dos pedidos concluídos (`Decimal`). |
| `total_orders(df)` | Quantidade de `pedido_id` únicos concluídos. |
| `products_sold(df)` | Soma das unidades (`quantidade`) em pedidos concluídos. |
| `unique_clients(df)` | Quantidade de `cliente_id` únicos com pedido concluído. |
| `average_ticket_value(df)` | Ticket médio (`receita_total / pedidos_concluidos`). |
| `cancellation_fee(df)` | Taxa de cancelamento em `%` considerando pedidos únicos. |
| `monthly_revenue(df)` | Receita concluída agrupada e ordenada por `mes`. |

### Agregações enviadas ao contexto (`build_data_context` em `src/chat_agent.py`)
- `filtros_ativos` e `periodo` (data inicial e final do recorte)
- `kpis` (receita concluída, concluídos, cancelados, totais, receita perdida, unidades, clientes únicos, ticket médio e taxa de cancelamento)
- `por_mes`, `por_categoria`, `por_canal`, `por_cidade`, `top_produtos` e `top_clientes` (cada um com receita, participação `%`, concluídos, cancelados, unidades e taxa de cancelamento)

### Capacidades do motor local (`_local_answer`) quando não há chave de API
Quando nenhuma API externa está configurada (ou em falha de rede), o chat responde localmente consultando:
- Resumo executivo, KPIs e ticket médio
- Melhor/pior mês e desempenho de um mês específico (ex.: *"dezembro"*)
- Análise de cancelamentos (por categoria, canal, cidade e mês)
- Rankings de produtos, categorias, canais, cidades e clientes
- Consulta direta a entidades (ex.: *"Quanto vendeu Eletrônicos?"*), pedidos (`PED-0010`) e clientes (`CLI-049`), com mini-tabelas na resposta

### Rotas da API local (`src/app.py`)
| Rota | Método | Função |
| --- | --- | --- |
| `/api/dashboard` | `GET` | Retorna KPIs, séries de gráficos, insights, tabela paginada e metadados ETL com filtros. |
| `/api/export` | `GET` | Baixa o CSV limpo e filtrado (`;` e `,`, UTF-8 BOM). |
| `/api/preprocess` | `POST` | Executa `src/preprocess.py` e devolve o log de diagnóstico. |
| `/api/upload` | `POST` | Valida e substitui `data/sales.csv`, reexecutando o ETL automaticamente. |
| `/api/chat/status` | `GET` | Informa provedor ativo e status dos provedores (sem expor chaves). |
| `/api/chat/config` | `POST` | Atualiza provedor, modelo e chave no `.env`. |
| `/api/chat` | `POST` | Responde perguntas usando o LLM ativo (com fallback local automático). |

---

## 4. Melhoria escolhida

A principal melhoria implementada no projeto foi o **Chat "Converse com os Dados" multi-provedor com fallback local determinístico e integração total aos filtros do painel**:

- **Zero dependências extras:** as chamadas REST para **Google Gemini, Groq, OpenAI, OpenRouter e Ollama** são feitas com `urllib.request` da biblioteca padrão do Python — o projeto continua leve, precisando apenas de `pandas`.
- **Funciona imediatamente e com resiliência:** mesmo sem chave de API (ou se o provedor externo ficar indisponível/sem cota), o chat ativa automaticamente o motor local baseado em `pandas` + `src/metrics.py` e sinaliza claramente qual motor respondeu em cada mensagem.
- **Consciência de contexto (filtros + histórico):** filtrar o dashboard por mês, categoria, canal, cidade ou status atualiza automaticamente o escopo analisado pelo chat.
- **Segurança prática de credenciais:** a configuração de LLM pela UI grava direto no `.env` (ignorado pelo Git) e o backend nunca devolve a chave em texto puro.
- **UI 100% offline e sem CDN:** dashboard responsivo em HTML/CSS/JS com gráficos SVG puros, tema claro/escuro e console ETL integrado.

---

## Estrutura de pastas

```text
projetoDIO- datapilot/
├── .agents/
├── .venv/
├── data/
│   └── sales.csv
├── data_processed/
│   └── sales_clean.csv
├── docs/
│   └── datapilot-chat-ia.png
├── src/
│   ├── app.py
│   ├── chat_agent.py
│   ├── metrics.py
│   └── preprocess.py
├── tests/
├── web/
│   └── index.html
├── .env
├── .env.example
├── .gitignore
├── .python-version
├── pyproject.toml
├── README.md
└── uv.lock
```
