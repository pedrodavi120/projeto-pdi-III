# UNIVERSIDADE FEDERAL DO RIO GRANDE DO NORTE (UFRN)
# ESCOLA AGRÍCOLA DE JUNDIAÍ (EAJ)
# ANÁLISE E DESENVOLVIMENTO DE SISTEMAS

**Disciplina:** TAD0018 — Processamento Digital de Imagens (Turma 01)  
**Projeto da Unidade III:** Recuperação de Informação por Imagem  
**Papel:** Arquiteto de Software  
**Autor:** Pedro Davi  
**Equipe:** Pedro Davi (Arquiteto de Software), Thiago de Lima (Engenheiro de PDI), Cleiton Mizael (Engenheiro de Recuperação de Informação)  
**Local e Ano:** Macaíba/RN, 2026  

---

## RESUMO

Este relatório técnico apresenta a especificação arquitetural, a implementação da infraestrutura cliente-servidor, os contratos de integração entre módulos e o desenho experimental para validação de desempenho e escalabilidade de um sistema de Recuperação de Informação por Imagem (*Content-Based Image Retrieval* — CBIR). A arquitetura desacopla a camada de apresentação web (React/TypeScript) e a API REST (FastAPI) das estratégias de extração de características visuais (abordagem tradicional de Processamento Digital de Imagens e modelo profundo DINOv2) e da indexação vetorial (FAISS), garantindo consistência entre indexação e consulta. Além da rastreabilidade completa dos requisitos funcionais (RF01–RF09) e não funcionais (RN01–RN08), define-se um protocolo experimental reproduzível para mensurar latência por estágio, vazão e consumo de recursos em função do volume de imagens indexadas.

**Palavras-chave:** Recuperação de Informação por Imagem. Arquitetura Cliente-Servidor. FastAPI. FAISS. DINOv2. Desempenho e Escalabilidade.

---

## SUMÁRIO

1. Introdução  
2. Arquitetura do Sistema  
   2.1 Visão Geral Cliente-Servidor e Fluxo de Dados  
   2.2 Componentes, Contratos e Formatos de Comunicação  
   2.3 Diagramas UML  
   2.4 Evidências de Atendimento aos Requisitos  
3. Desenho Experimental  
   3.1 Objetivo e Hipóteses  
   3.2 Variáveis, Fontes de Ruído e Métricas  
   3.3 Protocolo de Execução e Recursos Computacionais  
4. Resultados e Discussões  
5. Limitações e Sugestões de Melhoria  
6. Conclusão  
Referências  

---

## 1. INTRODUÇÃO

Sistemas de Recuperação de Informação por Imagem (CBIR) permitem consultar grandes acervos visuais a partir de uma imagem de referência, ordenando os resultados por similaridade visual. Conforme estabelecido para o Projeto da Unidade III da disciplina TAD0018 (EAJ/UFRN), o sistema deve suportar duas abordagens complementares de extração de características — uma tradicional baseada em segmentação, representação e descrição de Processamento Digital de Imagens (PDI), e outra profunda baseada no modelo pré-treinado DINOv2 — combinadas com indexação vetorial em FAISS.

No contexto da divisão de papéis da equipe, cabe ao **Arquiteto de Software** projetar a arquitetura cliente-servidor, definir os contratos e formatos de comunicação entre os componentes, implementar a camada de serviço, persistência e interface de usuário, além de elaborar e executar um desenho experimental voltado à avaliação de desempenho e escalabilidade do sistema. Este relatório encontra-se estruturado em conformidade com a norma ABNT NBR 10719.

---

## 2. ARQUITETURA DO SISTEMA

### 2.1 Visão Geral Cliente-Servidor e Fluxo de Dados

O sistema segue o padrão arquitetural **cliente-servidor em camadas** (RN01):

1. **Cliente Web (`frontend/`):** desenvolvido em React, TypeScript e Vite. Comunica-se exclusivamente via HTTP/REST com o servidor, oferecendo três visões principais: *Consulta Visual*, *Coleção & Indexação* e *Arquitetura & Status*.
2. **Servidor de Aplicação (`backend/`):** desenvolvido em Python 3.11 com FastAPI. Centraliza a validação de entrada, a persistência de metadados em banco relacional SQLite (`data/catalog.db`), o armazenamento físico de imagens (`data/images/`), a orquestração de indexação em lote (`data/indices/`) e a execução de consultas por similaridade sem persistir imagens externas na coleção (RF08).
3. **Módulos Plugáveis (`backend/app/modules/`):** isolam as responsabilidades de PDI (`extraction/traditional.py` e `extraction/deep_dinov2.py`, sob responsabilidade de Thiago de Lima) e de Recuperação de Informação (`retrieval/faiss_index.py`, sob responsabilidade de Cleiton Mizael) por meio de interfaces abstratas (`BaseFeatureExtractor` e `BaseVectorIndex`).

### 2.2 Componentes, Contratos e Formatos de Comunicação

- **Comunicação Cliente-Servidor:**
  - Envio de imagens da coleção (`POST /api/v1/collection/images`) e de consultas (`POST /api/v1/search`) em formato `multipart/form-data`.
  - Respostas e controle de indexação (`POST /api/v1/collection/index`) em `application/json` validado por esquemas Pydantic v2.
  - Entrega de miniaturas e imagens originais via `GET /api/v1/collection/images/{id}/file` com cabeçalho `Content-Type` verificado via Pillow.
- **Contrato Vetorial Interno (RN06 e RN07):**
  - Toda extração retorna `ExtractionResult` contendo um vetor `numpy.ndarray` unidimensional (`ndim == 1`), precisão `float32`, comprimento fixo e todos os valores finitos (`np.isfinite`).
  - Tanto `IndexingService` quanto `SearchService` consomem exatamente a mesma instância de `BaseFeatureExtractor`, garantindo por construção o atendimento ao requisito RN07.
- **Tratamento de Módulos Pendentes (Zero Dados Fictícios):**
  - Enquanto um extrator ou índice ainda não foi integrado, seu adaptador retorna `is_implemented = False` e lança `ComponentNotImplementedError` (HTTP `501`), evitando resultados simulados em produção.

### 2.3 Diagramas UML

Os diagramas completos de **Componentes**, **Sequência (Indexação e Consulta)** e **Entidade-Relacionamento (Catálogo SQLite)** em notação Mermaid encontram-se documentados em `docs/ARCHITECTURE.md` e devem ser exportados para figuras numeradas na versão final em PDF deste relatório.

### 2.4 Evidências de Atendimento aos Requisitos

- **RF01 e RF07:** persistência transacional em SQLite + disco (`ImageCatalog` e `ImageFileStore`), validada pelos testes em `backend/tests/test_collection_api.py`.
- **RF02, RF03, RF04, RF05, RF06 e RF08:** fluxo ponta a ponta de consulta com imagem externa, seleção de abordagem, parâmetro `top_k`, ordenação decrescente de similaridade e telemetria real em `backend/tests/test_search_integration.py`.
- **RN01, RN06, RN07 e RN08:** separação cliente-servidor, validação de invariantes vetoriais em `ExtractionResult`, compartilhamento único de extratores entre indexação e consulta e documentação completa no repositório (`README.md` e `docs/ARCHITECTURE.md`).

---

## 3. DESENHO EXPERIMENTAL

### 3.1 Objetivo e Hipóteses

Avaliar o desempenho computacional e a escalabilidade do sistema cliente-servidor em função do volume de imagens indexadas ($N$), identificando gargalos de processamento e limites operacionais.

- **H1:** O tempo de extração de características ($T_{extract}$), sobretudo no DINOv2 em CPU, representará a maior fração da latência de consulta quando comparado ao tempo de busca no índice FAISS ($T_{search}$).
- **H2:** O tempo de indexação em lote crescerá linearmente com $N$.
- **H3:** A variação de `top_k` $\in \{5, 10, 20\}$ terá impacto marginal sobre a latência total.

### 3.2 Variáveis, Fontes de Ruído e Métricas

- **Variáveis Independentes:** volume da coleção ($N \in \{50, 150, 300, 450\}$), abordagem (`traditional` vs. `deep`), `top_k` $\in \{5, 10, 20\}$ e concorrência de clientes ($C \in \{1, 4\}$).
- **Variáveis Dependentes:** latência ponta a ponta no cliente ($T_{e2e}$), decomposição no servidor ($T_{decode}$, $T_{extract}$, $T_{search}$), vazão (QPS), tempo de indexação em lote, memória residente (RSS em MB) e tamanho dos índices em disco.
- **Variáveis Controladas:** ambiente de hardware fixo, conjunto fixo de imagens externas de consulta, execução local do servidor sem recarregamento automático.
- **Controle de Ruído:** 3 execuções de aquecimento (*warm-up*) descartadas e 20 repetições formais por configuração, reportando média, desvio padrão e percentis p50, p95 e p99.

### 3.3 Protocolo de Execução e Recursos Computacionais

O protocolo é executado de forma automatizada pelos scripts `experiments/architect/run_architect_experiments.py` e `experiments/architect/benchmark_scalability.py`, que consultam `/api/v1/system/status` para registrar o ambiente computacional real utilizado:

- **Sistema Operacional:** Windows 10 (`Windows-10-10.0.19045-SP0`)
- **Python:** `3.11.9`
- **CPU:** 12 núcleos lógicos
- **Memória RAM Total:** `16.305,54 MB` (~16 GB)
- **Memória Base do Processo Servidor (RSS inicial):** `312,37 MB`

---

## 4. RESULTADOS E DISCUSSÕES

### 4.1 Escalabilidade da Indexação em Lote e Uso de Recursos

A Tabela 1 apresenta o tempo total de indexação em lote ($T_{index\_lote}$), a decomposição entre extração de características e inserção no FAISS, o tamanho dos arquivos de índice em disco (`.faiss` + `.meta.json`) e a memória residente do processo servidor (RSS) em função do volume $N$ da coleção.

**Tabela 1 — Desempenho de indexação em lote por volume $N$ e abordagem**

| $N$ | Abordagem | Extração (ms) | FAISS (ms) | Total (ms) | Tamanho em Disco (KB) | RSS após Indexação (MB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 50 | Tradicional (35D) | 529,27 | 2,36 | 539,29 | 9,31 | 321,56 |
| 150 | Tradicional (35D) | 1.395,53 | 1,53 | 1.403,33 | 27,37 | 322,61 |
| 300 | Tradicional (35D) | 2.773,56 | 2,36 | 2.783,30 | 54,47 | 323,13 |
| 450 | Tradicional (35D) | 4.060,85 | 1,84 | 4.071,36 | 81,57 | 323,05 |
| 50 | DINOv2 (384D) | 10.045,98 | 1,69 | 10.058,34 | 77,47 | 424,67 |
| 150 | DINOv2 (384D) | 10.173,88 | 2,01 | 10.182,56 | 231,86 | 443,49 |
| 300 | DINOv2 (384D) | 20.924,07 | 3,45 | 20.935,44 | 463,45 | 427,32 |
| 450 | DINOv2 (384D) | 29.409,53 | 3,39 | 29.421,23 | 695,04 | 428,28 |

![Escalabilidade da indexação em lote](../../experiments/architect/results/grafico_indexacao_escalabilidade.png)

Observa-se a confirmação da **hipótese H2**:
1. **Crescimento linear da extração:** na abordagem tradicional, o custo médio em regime estacionário estabiliza em torno de **9,0 ms por imagem** (4,07 s para 450 imagens). No DINOv2, o ponto $N = 50$ inclui o *cold start* de carregamento sob demanda do modelo `dinov2_vits14` (~6,5 s); a partir de $N = 150$, o tempo cresce linearmente em aproximadamente **65 ms por imagem** (29,42 s para 450 imagens).
2. **Custo residual do FAISS e crescimento do índice:** a etapa de indexação vetorial no FAISS levou no máximo **3,45 ms** em qualquer volume testado. Em disco, o índice cresce linearmente com $N \times D$: para 450 imagens, o índice tradicional ocupa **81,57 KB** (35D) contra **695,04 KB** no DINOv2 (384D).
3. **Consumo de memória RAM (RSS):** o carregamento do modelo DINOv2 eleva o RSS do processo de ~323 MB para **~428–443 MB** (+105 MB aproximadamente), permanecendo estável entre $N = 50$ e $N = 450$.

---

### 4.2 Latência de Consulta, Decomposição por Estágio e Impacto de `top_k`

A Tabela 2 sintetiza a latência ponta a ponta no cliente ($T_{e2e}$, com reutilização de conexão HTTP *keep-alive*), os percentis p50/p95/p99, a decomposição média no servidor ($T_{decode}$, $T_{extract}$, $T_{search}$) e a vazão (QPS) para a coleção completa ($N = 450$).

**Tabela 2 — Latência e vazão das consultas em $N = 450$ ($R = 20$ repetições após 3 *warm-ups*)**

| Abordagem | `top_k` | QPS | $T_{e2e}$ Média (ms) | p50 (ms) | p95 (ms) | p99 (ms) | $T_{decode}$ (ms) | $T_{extract}$ (ms) | $T_{search}$ (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tradicional | 5 | 136,33 | 7,10 | 6,90 | 8,41 | 8,70 | 0,19 | 3,56 | 0,07 |
| Tradicional | 10 | 135,74 | 7,09 | 7,03 | 7,36 | 8,57 | 0,19 | 3,51 | 0,09 |
| Tradicional | 20 | 135,52 | 7,09 | 7,01 | 7,54 | 8,50 | 0,18 | 3,41 | 0,10 |
| DINOv2 | 5 | 13,33 | 74,74 | 73,12 | 90,14 | 92,27 | 0,25 | 70,34 | 0,18 |
| DINOv2 | 10 | 14,52 | 68,56 | 67,43 | 77,72 | 78,57 | 0,21 | 64,40 | 0,17 |
| DINOv2 | 20 | 15,04 | 66,19 | 66,21 | 69,82 | 70,46 | 0,21 | 61,73 | 0,19 |

![Decomposição média da latência por estágio](../../experiments/architect/results/grafico_latencia_estagios.png)

Os resultados confirmam as hipóteses **H1** e **H3**:
- **Identificação objetiva do gargalo (H1):** na abordagem DINOv2 em CPU, a extração de características ($T_{extract} \approx 61,7\text{–}70,3\text{ ms}$) consome mais de **93%** do tempo total da consulta, enquanto a busca no índice FAISS + consulta de metadados no SQLite ($T_{search}$) leva menos de **0,20 ms**. Na abordagem tradicional, a extração leva cerca de **3,5 ms**, permitindo vazão superior a **135 QPS** com conexão persistente.
- **Impacto marginal de `top_k` (H3):** variar `top_k` entre 5, 10 e 20 alterou $T_{search}$ em apenas **0,01–0,03 ms**, sendo estatisticamente irrelevante frente ao custo de extração e serialização HTTP.

---

### 4.3 Comportamento sob Concorrência ($C = 1$ vs. $C = 4$)

Para avaliar o comportamento do servidor diante de múltiplas requisições simultâneas sem reaproveitamento de conexão TCP (simulando clientes independentes abrindo novas conexões HTTP por consulta em $N = 450$, `top_k = 5`), executou-se o comparativo entre fluxo sequencial ($C = 1$) e concorrente ($C = 4$).

**Tabela 3 — Vazão e latência sob abertura de nova conexão por requisição ($N = 450$)**

| Abordagem | Concorrência | Vazão (QPS) | Latência Média (ms) | p50 (ms) | p95 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Tradicional | $C = 1$ | 3,28 | 304,69 | 303,07 | 319,40 |
| Tradicional | $C = 4$ | 7,75 | 507,72 | 509,85 | 521,49 |
| DINOv2 | $C = 1$ | 2,57 | 389,50 | 388,53 | 406,25 |
| DINOv2 | $C = 4$ | 6,29 | 614,47 | 600,60 | 725,75 |

![Vazão sequencial vs concorrente](../../experiments/architect/results/grafico_concorrencia_qps.png)

Esse experimento evidencia um achado arquitetural relevante: ao abrir uma nova conexão TCP a cada requisição em `localhost` no Windows, o *overhead* de estabelecimento de conexão (~300 ms) supera largamente o tempo de processamento no servidor tradicional (5,3 ms), derrubando a vazão de 136 QPS (*keep-alive*) para 3,28 QPS. Ainda assim, com 4 clientes concorrentes ($C = 4$), a vazão agregada cresceu **2,36×** no modo tradicional (**7,75 QPS**) e **2,45×** no modo DINOv2 (**6,29 QPS**), demonstrando aproveitamento paralelo pelo servidor ASGI.

---

## 5. LIMITAÇÕES E SUGESTÕES DE MELHORIA

- **Execução síncrona de indexação em lote:** a rota `POST /api/v1/collection/index` executa de forma síncrona por requisição HTTP; para coleções muito extensas ($N > 5.000$), recomenda-se fila assíncrona com acompanhamento de progresso.
- **Inferência em CPU vs. GPU:** a ausência de aceleração por GPU aumenta $T_{extract}$ na abordagem DINOv2; sugere-se uso de *batching* na indexação e execução em CUDA quando disponível.
- **Persistência em nó único:** o uso de SQLite e arquivos locais atende ao escopo acadêmico com baixa latência, podendo ser migrado para PostgreSQL e armazenamento de objetos em cenários distribuídos.

---

## 6. CONCLUSÃO

A arquitetura cliente-servidor implantada entregou uma base modular, testável e totalmente rastreável aos requisitos funcionais e não funcionais do projeto, integrando os módulos de PDI (Thiago de Lima) e Recuperação Vetorial FAISS (Cleiton Mizael) sem alterações nos contratos iniciais. Os experimentos de desempenho e escalabilidade em coleções de 50 a 450 imagens confirmaram que: (i) a indexação cresce linearmente com $N$ (~9 ms/imagem no modo tradicional e ~65 ms/imagem no DINOv2 após o carregamento do modelo); (ii) o gargalo dominante das consultas reside na etapa de extração DINOv2 em CPU (~62–70 ms, >93% do tempo), enquanto a busca no FAISS permanece abaixo de 0,2 ms e insensível à variação de `top_k`; e (iii) a reutilização de conexões HTTP (*keep-alive*) é determinante para sustentar alta vazão no cliente-servidor.

---

## REFERÊNCIAS

ABNT. **NBR 10719: Informação e documentação — Relatório técnico e/ou científico — Apresentação**. Rio de Janeiro: ABNT, 2015.

DOUZE, Matthijs et al. **The Faiss library**. arXiv preprint arXiv:2401.08281, 2024. Disponível em: https://github.com/facebookresearch/faiss.

OQUAB, Maxime et al. **DINOv2: Learning Robust Visual Features without Supervision**. Transactions on Machine Learning Research, 2024. Disponível em: https://github.com/facebookresearch/dinov2.

RAMÍREZ, Sebastián. **FastAPI documentation**. Disponível em: https://fastapi.tiangolo.com/.
