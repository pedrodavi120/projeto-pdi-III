# Sistema de Recuperação de Informação por Imagem (CBIR)

**Disciplina:** TAD0018 — Processamento Digital de Imagens (Turma 01)  
**Instituição:** Escola Agrícola de Jundiaí (EAJ) / Universidade Federal do Rio Grande do Norte (UFRN)  
**Projeto:** Unidade III — Recuperação de Informação por Imagem
**Professor:** Antonino Alves Feitosa Neto

---

## Equipe e Papéis

| Integrante | Papel no Projeto | Responsabilidades Principais |
| :--- | :--- | :--- |
| **Pedro Davi** | Arquiteto de Software | Arquitetura cliente-servidor, contratos de integração, persistência (SQLite + arquivos), API REST, interface web e validação de desempenho/escalabilidade. |
| **Thiago de Lima** | Engenheiro de Processamento Digital de Imagens | Abordagem tradicional (segmentação, representação e descrição) e abordagem profunda (DINOv2 pré-treinado) + validação de qualidade e invariância das representações. |
| **Cleiton Mizael** | Engenheiro de Recuperação de Informação | Indexação vetorial com FAISS, métricas de similaridade, busca top-K e avaliação da qualidade de recuperação. |

---

## Estrutura do Repositório

```text
projeto-pdi-III/
├── .env.example                 # Variáveis de ambiente documentadas
├── .gitignore                   # Regras de exclusão de artefatos locais
├── README.md                    # Documentação principal (RN08)
├── backend/
│   ├── pyproject.toml           # Configuração do pytest
│   ├── requirements.txt         # Dependências base do servidor FastAPI
│   ├── requirements-pdi.txt     # Dependências dos extratores (OpenCV, PyTorch)
│   ├── requirements-ir.txt      # Dependências de recuperação vetorial (FAISS)
│   ├── app/
│   │   ├── main.py              # Ponto de entrada FastAPI + CORS + handlers de erro
│   │   ├── core/
│   │   │   ├── config.py        # Configurações via variáveis de ambiente
│   │   │   ├── container.py     # Injeção de dependências dos serviços e módulos
│   │   │   ├── exceptions.py    # Hierarquia de erros (inclui HTTP 501)
│   │   │   └── interfaces/      # Contratos formais (BaseFeatureExtractor, BaseVectorIndex)
│   │   ├── storage/             # Catálogo SQLite e armazenamento seguro de imagens
│   │   ├── services/            # CollectionService, IndexingService, SearchService
│   │   ├── api/v1/              # Rotas REST (/health, /system/status, /collection, /search)
│   │   └── modules/
│   │       ├── extraction/      # Módulos de Thiago de Lima (Tradicional + DINOv2)
│   │       └── retrieval/       # Módulo de Cleiton Mizael (FAISS)
│   └── tests/                   # Suíte automatizada (contratos, API, integração)
├── frontend/                    # Cliente Web (React + TypeScript + Vite)
├── data/
│   ├── images/                  # Imagens da coleção indexada
│   └── indices/                 # Índices vetoriais persistidos (.faiss)
├── experiments/
│   ├── architect/               # Benchmark de escalabilidade e latência do servidor
│   ├── pdi/                     # Experimentos de Thiago de Lima
│   └── ir/                      # Experimentos de Cleiton Mizael
└── docs/
    ├── Projeto_da_Unidade_III.pdf
    ├── ARCHITECTURE.md          # Arquitetura detalhada, diagramas UML e matriz RF/RN
    ├── EXPERIMENTAL_DESIGN_ARCHITECT.md
    ├── EXPERIMENTAL_DESIGN_PDI.md
    ├── EXPERIMENTAL_DESIGN_IR.md
    └── reports/
        ├── relatorio_arquiteto_pedro_davi.md
        └── relatorio_pdi_thiago_lima.md
```

---

## Requisitos de Sistema e Instalação

### Pré-requisitos
- **Python 3.11+**
- **Node.js 20+** e **npm 10+**

### 1. Configuração do Ambiente

Copie o arquivo `.env.example` para `.env` na raiz do repositório caso deseje customizar portas, limites de upload ou diretórios:

**Windows (PowerShell):**
```powershell
Copy-Item .env.example .env
```

**Linux / macOS:**
```bash
cp .env.example .env
```

### 2. Instalação e Execução do Backend (FastAPI)

**Windows (PowerShell):**
```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt -r requirements-pdi.txt -r requirements-ir.txt
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

**Linux / macOS:**
```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-pdi.txt -r requirements-ir.txt
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

A documentação interativa da API (Swagger/OpenAPI) ficará disponível em: `http://localhost:8000/docs`.

### 3. Instalação e Execução do Frontend (React + Vite)

Em outro terminal, a partir da raiz do projeto:

```bash
cd frontend
npm install
npm run dev
```

Acesse o cliente web em `http://localhost:5173`.

### 4. Execução dos Testes Automatizados (Backend)

**Windows (PowerShell):**
```powershell
cd backend
.\.venv\Scripts\Activate.ps1
pytest -v
```

**Linux / macOS:**
```bash
cd backend
source .venv/bin/activate
pytest -v
```

### 5. Build de Produção do Frontend

```bash
cd frontend
npx tsc --noEmit
npm run build
```

---

## Guia de Integração para a Equipe

A arquitetura desacopla a camada cliente-servidor dos algoritmos de PDI e Recuperação de Informação por meio de interfaces abstratas em `backend/app/core/interfaces/`:

- **Thiago de Lima (Engenheiro de PDI):**
  - Implementar `TraditionalFeatureExtractor` em `backend/app/modules/extraction/traditional.py`
  - Implementar `DinoV2FeatureExtractor` em `backend/app/modules/extraction/deep_dinov2.py`
  - Consultar instruções detalhadas em `backend/app/modules/extraction/README.md`
- **Cleiton Mizael (Engenheiro de Recuperação de Informação):**
  - Implementar `FaissVectorIndex` em `backend/app/modules/retrieval/faiss_index.py`
  - Consultar instruções detalhadas em `backend/app/modules/retrieval/README.md`

Enquanto esses módulos não forem implementados, o sistema permanece **100% operacional** para gestão da coleção e telemetria real, retornando explicitamente status `not_implemented` (HTTP `501`) nas rotas de indexação e busca por similaridade (sem dados fictícios em produção).

---

## Entrega e Empacotamento (SIGAA)

Conforme especificado em `docs/Projeto_da_Unidade_III.pdf`:
- Todos os artefatos (código-fonte, documentação, relatórios individuais ABNT NBR 10719 e slides) devem ser compactados em `.zip` e enviados pelo SIGAA.
- **Limite de tamanho (15 MB):** caso a base de imagens em `data/images/` ultrapasse o limite do SIGAA, exclua os arquivos de imagem binários do `.zip` e registre abaixo o link público do repositório da base de imagens:
  - **Link da base de imagens (se > 15 MB):** `https://github.com/pedrodavi120/projeto-pdi-III/tree/main/data/images`
- Antes de gerar o `.zip`, remova ambientes locais pesados (`.venv/`, `frontend/node_modules/`, `frontend/dist/`, `__pycache__/`).
