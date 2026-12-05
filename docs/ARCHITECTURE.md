# Arquitetura do Sistema — Recuperação de Informação por Imagem (CBIR)

**Disciplina:** TAD0018 — Processamento Digital de Imagens (Turma 01)  
**Instituição:** EAJ / UFRN  
**Arquiteto de Software:** Pedro Davi  

---

## 1. Visão Geral Arquitetural (RN01)

O sistema adota uma arquitetura **cliente-servidor em camadas desacopladas**, separando:
- **Cliente Web (`frontend/`):** SPA em React + TypeScript + Vite responsável pela interação com o usuário (upload de coleção, disparo de indexação, envio de consulta visual, seleção de abordagem, configuração de `top_k` e inspeção de telemetria).
- **Servidor REST (`backend/`):** API HTTP em Python + FastAPI responsável por validação de arquivos, persistência em catálogo SQLite e disco, orquestração dos pipelines de extração e indexação/busca vetorial e exposição de métricas reais de execução.
- **Módulos Plugáveis (`backend/app/modules/`):**
  - `extraction/` (Thiago de Lima — Engenheiro de PDI): implementações das abordagens tradicional (`TraditionalFeatureExtractor`) e profunda (`DinoV2FeatureExtractor`).
  - `retrieval/` (Cleiton Mizael — Engenheiro de Recuperação de Informação): adaptador FAISS (`FaissVectorIndex`).

---

## 2. Diagramas UML

### 2.1 Diagrama de Componentes

```mermaid
flowchart LR
    subgraph Cliente["Cliente Web (React + TypeScript + Vite)"]
        UI_Search["SearchView (RF02–RF08)"]
        UI_Collection["CollectionView (RF01, RF07)"]
        UI_Status["SystemStatusView"]
        HTTP_Client["API Client (fetch)"]
        UI_Search --> HTTP_Client
        UI_Collection --> HTTP_Client
        UI_Status --> HTTP_Client
    end

    subgraph Servidor["Servidor REST (FastAPI)"]
        API["Rotas REST v1 (/api/v1/*)"]
        Svc_Col["CollectionService"]
        Svc_Idx["IndexingService"]
        Svc_Src["SearchService"]
        IExt["<<interface>> BaseFeatureExtractor"]
        IIdx["<<interface>> BaseVectorIndex"]

        API --> Svc_Col
        API --> Svc_Idx
        API --> Svc_Src
        Svc_Idx --> IExt
        Svc_Idx --> IIdx
        Svc_Src --> IExt
        Svc_Src --> IIdx
    end

    subgraph Persistencia["Persistência Local"]
        SQLite[("SQLite catalog.db")]
        DiskImg[("data/images/*")]
        DiskIdx[("data/indices/*.faiss")]
    end

    subgraph Modulos["Módulos Plugáveis da Equipe"]
        Trad["TraditionalFeatureExtractor (Thiago)"]
        Dino["DinoV2FeatureExtractor (Thiago)"]
        Faiss["FaissVectorIndex (Cleiton)"]
    end

    HTTP_Client <-->|"HTTP / JSON / multipart"| API
    Svc_Col --> SQLite
    Svc_Col --> DiskImg
    Svc_Idx --> SQLite
    Svc_Idx --> DiskImg
    Svc_Src --> SQLite
    Trad -.->|implementa| IExt
    Dino -.->|implementa| IExt
    Faiss -.->|implementa| IIdx
    Faiss --> DiskIdx
```

### 2.2 Diagrama de Sequência — Indexação da Coleção

```mermaid
sequenceDiagram
    actor U as Usuário
    participant FE as Frontend (CollectionView)
    participant API as FastAPI (/collection/index)
    participant IS as IndexingService
    participant DB as SQLite + ImageFileStore
    participant EXT as BaseFeatureExtractor (Thiago)
    participant IDX as BaseVectorIndex / FAISS (Cleiton)

    U->>FE: Seleciona abordagem e clica "Indexar"
    FE->>API: POST /api/v1/collection/index {approach}
    API->>IS: build_index(approach)
    IS->>DB: list_all()
    loop Para cada imagem da coleção
        IS->>DB: read_bytes(stored_filename)
        IS->>EXT: extract(image_bytes)
        EXT-->>IS: ExtractionResult(vector float32)
    end
    IS->>IDX: reset(dimension)
    IS->>IDX: add(image_ids, matrix_NxD)
    IS->>IDX: save(data/indices/<approach>.faiss)
    IS->>DB: mark_indexed(approach, image_ids)
    IS-->>API: IndexingReport (tempos e dimensão)
    API-->>FE: HTTP 200 JSON (ou 501 se módulo pendente)
```

### 2.3 Diagrama de Sequência — Consulta por Imagem Externa (RF02–RF08, RN07)

```mermaid
sequenceDiagram
    actor U as Usuário
    participant FE as Frontend (SearchView)
    participant API as FastAPI (/search)
    participant SS as SearchService
    participant FS as ImageFileStore
    participant EXT as BaseFeatureExtractor (Thiago)
    participant IDX as BaseVectorIndex / FAISS (Cleiton)
    participant DB as ImageCatalog (SQLite)

    U->>FE: Envia imagem externa + approach + top_k
    FE->>API: POST /api/v1/search (multipart/form-data)
    API->>SS: search_by_image(bytes, approach, top_k)
    SS->>FS: validate_bytes(bytes) [sem persistir]
    SS->>EXT: extract(bytes) [mesmo pipeline da indexação - RN07]
    EXT-->>SS: ExtractionResult(vector float32)
    SS->>IDX: search(vector, min(top_k, indexed_count))
    IDX-->>SS: list[IndexMatch] ordenada
    SS->>DB: get_many(matched_ids)
    DB-->>SS: Metadados das imagens (RF07)
    SS-->>API: SearchResponseData + SearchTelemetry
    API-->>FE: HTTP 200 JSON (ranking + image_url + telemetria)
```

### 2.4 Diagrama Entidade-Relacionamento — Catálogo SQLite

```mermaid
erDiagram
    IMAGES {
        TEXT id PK "UUID v4"
        TEXT stored_filename "UUID + extensão"
        TEXT original_filename "Nome original"
        TEXT label "Rótulo opcional"
        TEXT category "Categoria opcional"
        TEXT mime_type "image/jpeg, image/png, ..."
        INTEGER file_size_bytes "Tamanho em bytes"
        INTEGER width "Largura em pixels"
        INTEGER height "Altura em pixels"
        TEXT sha256 "Hash SHA-256"
        TEXT created_at "Timestamp ISO-8601 UTC"
        INTEGER indexed_traditional "0 ou 1"
        INTEGER indexed_deep "0 ou 1"
    }
```

---

## 3. Formatos de Dados e Protocolos de Comunicação

### 3.1 Protocolo HTTP/REST
- **Base URL:** `/api/v1`
- **Upload de coleção (`POST /api/v1/collection/images`):** `multipart/form-data` com campo `files` (um ou mais binários) e campos opcionais `label` e `category`. Retorna `201 Created` com metadados persistidos e `image_url`.
- **Consulta (`POST /api/v1/search`):** `multipart/form-data` com `file` (imagem externa), `approach` (`"traditional"` | `"deep"`) e `top_k` (`1..100`). Retorna `200 OK` com lista ordenada de resultados, metadados e telemetria (`decode_ms`, `extraction_ms`, `search_ms`, `total_ms`).
- **Indexação (`POST /api/v1/collection/index`):** `application/json` com `{"approach": "traditional" | "deep" | "both"}`.
- **Servimento de imagens (`GET /api/v1/collection/images/{id}/file`):** resposta binária com `Content-Type` correspondente ao formato validado via Pillow.

### 3.2 Contrato Vetorial Interno (RN06 / RN07)
- Toda extração retorna `ExtractionResult`:
  - `vector`: `numpy.ndarray` unidimensional (`ndim == 1`), `dtype == numpy.float32`, comprimento fixo (`> 0`), todos os valores finitos (`np.isfinite`).
  - `extraction_time_ms`: `float`.
  - `metadata`: dicionário livre para diagnósticos do extrator.
- Toda indexação em lote concatena os vetores em matriz contígua `(N, D)` `float32`, garantindo compatibilidade direta com `faiss.Index`.

### 3.3 Padronização de Erros
Todos os erros de domínio retornam JSON uniforme:
```json
{
  "code": "component_not_implemented",
  "message": "Descrição legível do erro.",
  "details": {}
}
```
Principais códigos HTTP: `400` (`invalid_image`), `404` (`image_not_found`), `409` (`collection_empty`, `index_not_ready`), `500` (`contract_violation`), `501` (`component_not_implemented`).

---

## 4. Matriz de Rastreabilidade de Requisitos (RF01–RF09 e RN01–RN08)

| Requisito | Descrição Resumida | Responsável | Evidência Arquitetural / Implementação |
| :--- | :--- | :--- | :--- |
| **RF01** | Criação e armazenamento de coleção de imagens | Pedro Davi | `CollectionService`, `ImageCatalog`, `ImageFileStore`, `POST /collection/images` |
| **RF02** | Consultas utilizando imagem de entrada | Pedro Davi | `SearchService`, `POST /api/v1/search`, `SearchView.tsx` |
| **RF03** | Seleção da abordagem na consulta (`traditional` / `deep`) | Pedro Davi | `ApproachType` em `POST /api/v1/search`, seletor em `SearchView.tsx` |
| **RF04** | Disponibilizar abordagens tradicional e profunda | Pedro / Thiago | Contratos `BaseFeatureExtractor`, `TraditionalFeatureExtractor`, `DinoV2FeatureExtractor` |
| **RF05** | Apresentar imagens ordenadas por similaridade visual | Pedro / Cleiton | Ordenação estrita em `SearchService` + `BaseVectorIndex.search` + cards ranqueados |
| **RF06** | Configurar quantidade de resultados (`top_k`) | Pedro Davi | Parâmetro `top_k` (`1..100`) na API e slider/input em `SearchView.tsx` |
| **RF07** | Apresentar informações que identifiquem as imagens | Pedro Davi | `ImageMetadataResponse` (`id`, `original_filename`, `label`, `category`, dimensões, `image_url`) |
| **RF08** | Consultas com imagens externas à coleção | Pedro Davi | `SearchService.search_by_image` valida e processa em memória sem gravar no catálogo |
| **RF09** | Produzir descritores numéricos na abordagem tradicional | Thiago de Lima | `TraditionalFeatureExtractor.extract` -> `ExtractionResult` |
| **RN01** | Arquitetura cliente-servidor | Pedro Davi | Cliente React/Vite (`frontend/`) + Servidor FastAPI (`backend/`) |
| **RN02** | Uso do FAISS para indexação e recuperação | Cleiton Mizael | `FaissVectorIndex` (`backend/app/modules/retrieval/faiss_index.py`) |
| **RN03** | Técnicas de segmentação, representação e descrição | Thiago de Lima | `TraditionalFeatureExtractor` |
| **RN04** | Segmentação alimenta representação e descrição | Thiago de Lima | Pipeline interno de `TraditionalFeatureExtractor` |
| **RN05** | Abordagem profunda utilizando DINOv2 | Thiago de Lima | `DinoV2FeatureExtractor` |
| **RN06** | Representações compatíveis com indexação por similaridade | Pedro / Thiago / Cleiton | Validação em `ExtractionResult.__post_init__` (`1D float32` finito) |
| **RN07** | Mesma extração na consulta e na indexação | Pedro Davi | `IndexingService` e `SearchService` compartilham a mesma instância `BaseFeatureExtractor` |
| **RN08** | Documentação para instalação, execução e utilização | Pedro Davi | `README.md`, `.env.example`, `ARCHITECTURE.md` |
