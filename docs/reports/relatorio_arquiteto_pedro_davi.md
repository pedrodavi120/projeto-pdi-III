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

- **Variáveis Independentes:** volume da coleção ($N \in \{50, 200, 500, 1000\}$), abordagem (`traditional` vs. `deep`), `top_k` $\in \{5, 10, 20\}$.
- **Variáveis Dependentes:** latência ponta a ponta no cliente ($T_{e2e}$), decomposição no servidor ($T_{decode}$, $T_{extract}$, $T_{search}$), vazão (QPS), tempo de indexação em lote, memória residente (RSS em MB) e tamanho dos índices em disco.
- **Variáveis Controladas:** ambiente de hardware fixo, conjunto fixo de imagens externas de consulta, execução local do servidor sem recarregamento automático.
- **Controle de Ruído:** 3 execuções de aquecimento (*warm-up*) descartadas e 20 repetições formais por configuração, reportando média, desvio padrão e percentis p50, p95 e p99.

### 3.3 Protocolo de Execução e Recursos Computacionais

O protocolo é executado de forma automatizada pelo script `experiments/architect/benchmark_scalability.py`, que consulta `/api/v1/system/status` antes e depois da bateria de testes para registrar exatamente a configuração de CPU, memória RAM, versão do Python e sistema operacional utilizados.

---

## 4. RESULTADOS E DISCUSSÕES

> **[A PREENCHER APÓS EXECUÇÃO DO BENCHMARK COM OS MÓDULOS DE THIAGO DE LIMA E CLEITON MIZAEL INTEGRADOS]**
>
> Nesta seção serão inseridas as tabelas e gráficos estatísticos gerados a partir dos arquivos CSV/JSON produzidos por `experiments/architect/benchmark_scalability.py`:
> 1. Tabela comparativa de latência ($T_{decode}$, $T_{extract}$, $T_{search}$, $T_{e2e}$ — média, p50, p95, p99) por abordagem e por volume $N$.
> 2. Gráfico de escalabilidade do tempo de indexação em lote vs. $N$.
> 3. Gráfico de decomposição percentual da latência (identificação objetiva do gargalo).
> 4. Discussão sobre condições de funcionamento, consumo de memória RSS e comparação entre as abordagens tradicional e profunda.

---

## 5. LIMITAÇÕES E SUGESTÕES DE MELHORIA

- **Execução síncrona de indexação em lote:** a rota `POST /api/v1/collection/index` executa de forma síncrona por requisição HTTP; para coleções muito extensas ($N > 5.000$), recomenda-se fila assíncrona com acompanhamento de progresso.
- **Inferência em CPU vs. GPU:** a ausência de aceleração por GPU aumenta $T_{extract}$ na abordagem DINOv2; sugere-se uso de *batching* na indexação e execução em CUDA quando disponível.
- **Persistência em nó único:** o uso de SQLite e arquivos locais atende ao escopo acadêmico com baixa latência, podendo ser migrado para PostgreSQL e armazenamento de objetos em cenários distribuídos.

---

## 6. CONCLUSÃO

A arquitetura cliente-servidor implantada estabelece uma base modular, testável e rastreável aos requisitos do projeto, permitindo que os trabalhos de Processamento Digital de Imagens e Recuperação de Informação evoluam de forma independente sem comprometer a integridade dos dados ou dos experimentos de escalabilidade. `[Conclusão final sobre os gargalos observados a ser completada após a execução da bateria experimental final.]`

---

## REFERÊNCIAS

ABNT. **NBR 10719: Informação e documentação — Relatório técnico e/ou científico — Apresentação**. Rio de Janeiro: ABNT, 2015.

DOUZE, Matthijs et al. **The Faiss library**. arXiv preprint arXiv:2401.08281, 2024. Disponível em: https://github.com/facebookresearch/faiss.

OQUAB, Maxime et al. **DINOv2: Learning Robust Visual Features without Supervision**. Transactions on Machine Learning Research, 2024. Disponível em: https://github.com/facebookresearch/dinov2.

RAMÍREZ, Sebastián. **FastAPI documentation**. Disponível em: https://fastapi.tiangolo.com/.
