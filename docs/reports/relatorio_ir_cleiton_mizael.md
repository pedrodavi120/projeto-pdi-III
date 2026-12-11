# UNIVERSIDADE FEDERAL DO RIO GRANDE DO NORTE (UFRN)
# ESCOLA AGRÍCOLA DE JUNDIAÍ (EAJ)
# ANÁLISE E DESENVOLVIMENTO DE SISTEMAS

**Disciplina:** TAD0018 — Processamento Digital de Imagens (Turma 01)  
**Projeto da Unidade III:** Recuperação de Informação por Imagem  
**Papel:** Engenheiro de Recuperação de Informação  
**Autor:** Cleiton Mizael  
**Equipe:** Pedro Davi (Arquiteto de Software), Thiago de Lima (Engenheiro de PDI), Cleiton Mizael (Engenheiro de Recuperação de Informação)  
**Local e Ano:** Macaíba/RN, 2026  

---

## RESUMO

Este relatório técnico documenta o projeto, a implementação da indexação vetorial com a biblioteca FAISS (*Facebook AI Similarity Search*), a definição das medidas de similaridade e o desenho experimental para avaliação da qualidade e do desempenho de recuperação em um sistema de Recuperação de Informação por Imagem (*Content-Based Image Retrieval* — CBIR). O módulo `FaissVectorIndex` foi integrado à arquitetura cliente-servidor para atender de forma unificada às abordagens tradicional de Processamento Digital de Imagens (35 dimensões) e profunda com DINOv2 (384 dimensões), oferecendo persistência em disco (`.faiss` e `.meta.json`), busca exata (`IndexFlatIP` e `IndexFlatL2`) e suporte a índices aproximados (`IndexIVFFlat` e `IndexHNSWFlat`). O protocolo experimental avalia métricas clássicas de Recuperação de Informação (`Precision@K`, `Recall@K`, `MAP@K`, `MRR`, `nDCG@K`), latência de consulta e análise qualitativa de falsos positivos e falsos negativos sobre a base *Swedish Leaf*.

**Palavras-chave:** Recuperação de Informação por Imagem. FAISS. Indexação Vetorial. Similaridade do Cosseno. Avaliação de Recuperação. DINOv2.

---

## SUMÁRIO

1. Introdução  
2. Indexação Vetorial e Medidas de Similaridade  
   2.1 Estratégia de Indexação nas Abordagens Tradicional e Profunda  
   2.2 Medidas de Similaridade e Estruturas FAISS Suportadas  
   2.3 Persistência, Mapeamento de Identificadores e Diagrama UML  
3. Desenho Experimental  
   3.1 Objetivo e Hipóteses  
   3.2 Critério de Relevância e Base de Imagens  
   3.3 Variáveis, Fontes de Ruído e Métricas  
   3.4 Protocolo de Execução Reproduzível  
4. Resultados e Discussões  
5. Vantagens, Limitações e Sugestões de Melhoria  
6. Conclusão  
Referências  

---

## 1. INTRODUÇÃO

Em sistemas de Recuperação de Informação por Imagem (CBIR), a qualidade percebida pelo usuário depende tanto da capacidade descritiva dos vetores visuais extraídos quanto da forma como esses vetores são indexados, comparados e ranqueados. No escopo do Projeto da Unidade III da disciplina TAD0018 (EAJ/UFRN), o sistema compara duas representações complementares — uma abordagem tradicional de Processamento Digital de Imagens (PDI) e uma abordagem profunda baseada no modelo pré-treinado DINOv2 — utilizando obrigatoriamente a biblioteca **FAISS** para indexação e busca por similaridade (`RN02`).

No contexto da equipe, cabe ao **Engenheiro de Recuperação de Informação** projetar e implementar o módulo de indexação vetorial, definir as métricas de similaridade e estruturas de índice empregadas em ambas as abordagens, elaborar critérios formais de relevância e conduzir a avaliação experimental da qualidade e velocidade das consultas, incluindo o diagnóstico de erros de recuperação. Este relatório segue as diretrizes da norma ABNT NBR 10719.

---

## 2. INDEXAÇÃO VETORIAL E MEDIDAS DE SIMILARIDADE

### 2.1 Estratégia de Indexação nas Abordagens Tradicional e Profunda

Para respeitar o desacoplamento definido pela arquitetura do sistema (`RN01`, `RN06` e `RN07`), implementou-se a classe `FaissVectorIndex` em `backend/app/modules/retrieval/faiss_index.py`, aderente ao contrato abstrato `BaseVectorIndex`. O servidor instancia dois índices independentes — um para a abordagem **tradicional** e outro para a abordagem **profunda**:

1. **Abordagem Tradicional (35 dimensões):** indexa os vetores `float32` produzidos por `TraditionalFeatureExtractor` (9 descritores de forma — 7 Momentos de Hu, circularidade e razão de aspecto —, 24 bins de histograma HSV e 2 descritores de textura em escala de cinza), previamente normalizados pela norma L2. O índice persistido é armazenado em `data/indices/traditional.faiss` com metadados em `data/indices/traditional.meta.json`.
2. **Abordagem Profunda — DINOv2 (384 dimensões):** indexa os embeddings `float32` extraídos pelo modelo `dinov2_vits14` (`DinoV2FeatureExtractor`), também normalizados pela norma L2. O índice persistido é armazenado em `data/indices/deep.faiss` com metadados em `data/indices/deep.meta.json`.

Durante a indexação em lote (`IndexingService.build_index`), os vetores de todas as imagens cadastradas no catálogo SQLite são empilhados em uma matriz contígua `(N, D)` em `float32`, o índice é reiniciado (`reset(D)`), populado (`add(image_ids, matrix)`) e salvo em disco (`save(path)`). Na consulta (`SearchService.search_by_image`), o mesmo extrator da indexação gera o vetor 1D da imagem externa e o índice retorna os `min(top_k, N)` vizinhos mais próximos ordenados por similaridade decrescente (`RF05`, `RF06`).

### 2.2 Medidas de Similaridade e Estruturas FAISS Suportadas

O adaptador `FaissVectorIndex` implementa duas métricas de comparação e três estruturas de índice FAISS, permitindo tanto operação exata em produção quanto comparação experimental controlada:

- **Similaridade do Cosseno (`metric="cosine"`, padrão em produção):** aplica normalização L2 em cópia contígua dos vetores (`faiss.normalize_L2`) e utiliza produto interno (`faiss.METRIC_INNER_PRODUCT`). Para vetores unitários $\hat{u}$ e $\hat{v}$, o produto interno equivale exatamente à similaridade do cosseno:
  $$\text{score}(\hat{u}, \hat{v}) = \langle \hat{u}, \hat{v} \rangle \in [-1, 1], \qquad \text{distance}(\hat{u}, \hat{v}) = 1 - \text{score}(\hat{u}, \hat{v}) \in [0, 2]$$
- **Distância Euclidiana (`metric="l2"`):** utiliza `faiss.METRIC_L2`. Como o FAISS retorna a distância Euclidiana ao quadrado ($\|u - v\|_2^2$), o adaptador extrai a raiz quadrada $d = \sqrt{\max(0, \|u - v\|_2^2)}$ e converte em *score* crescente de similaridade em $(0, 1]$:
  $$\text{score}(u, v) = \frac{1}{1 + d}$$
- **Estruturas de índice suportadas:**
  - `flat` (`IndexFlatIP` / `IndexFlatL2`, padrão em produção): busca exata por força bruta, garantindo 100% de fidelidade na ordenação e custo sub-milissegundo para coleções de centenas a poucos milhares de vetores;
  - `ivf_flat` (`IndexIVFFlat`): particiona o espaço vetorial em `nlist` centróides via *k-means* e restringe a busca às `nprobe` listas invertidas mais próximas;
  - `hnsw` (`IndexHNSWFlat`): grafo hierárquico navegável parametrizado por conectividade `M`, `efConstruction` e `efSearch`.

### 2.3 Persistência, Mapeamento de Identificadores e Diagrama UML

Como os índices planos do FAISS atribuem identificadores inteiros sequenciais (`0, 1, ..., N-1`), o adaptador mantém uma lista posicional sincronizada `image_ids: list[str]` relacionando cada posição interna do FAISS ao UUID da imagem no catálogo SQLite. A persistência grava o índice serializado via `faiss.serialize_index` no arquivo `.faiss` (compatível com caminhos Unicode) e grava o arquivo complementar `.meta.json` com a lista de IDs, dimensão, métrica e parâmetros de busca. Na inicialização do servidor, `IndexingService.load_persisted_indices()` recarrega o índice via `faiss.deserialize_index` e valida a consistência entre `index.ntotal` e o tamanho do mapeamento antes de ativá-lo em memória.

```mermaid
classDiagram
    class BaseVectorIndex {
        <<interface>>
        +approach: ApproachType
        +name: str
        +dimension: int
        +is_implemented: bool
        +add(image_ids, vectors)
        +search(query_vector, top_k) list~IndexMatch~
        +save(path)
        +load(path) bool
        +size() int
        +reset(dimension)
    }

    class FaissVectorIndex {
        -_approach: ApproachType
        -_metric: MetricType
        -_index_type: IndexType
        -_dimension: int
        -_index: faiss.Index
        -_id_map: list~str~
        +add(image_ids, vectors)
        +search(query_vector, top_k) list~IndexMatch~
        +save(path)
        +load(path) bool
        +size() int
        +reset(dimension)
    }

    class IndexMatch {
        +image_id: str
        +score: float
        +distance: float
        +rank: int
    }

    BaseVectorIndex <|.. FaissVectorIndex : implementa
    FaissVectorIndex ..> IndexMatch : retorna
```

---

## 3. DESENHO EXPERIMENTAL

### 3.1 Objetivo e Hipóteses

Avaliar a qualidade da recuperação de imagens e a velocidade das consultas nas abordagens tradicional e profunda, medindo o efeito da representação visual, da métrica de similaridade, da estrutura de índice FAISS e do parâmetro `top_k`, além de mapear os cenários em que imagens relevantes deixam de ser recuperadas ou imagens inadequadas ocupam o topo do ranking.

- **H1:** A abordagem profunda (DINOv2, 384D) superará consistentemente a abordagem tradicional (35D) em `Precision@K`, `Recall@K`, `MAP@K`, `MRR` e `nDCG@K`.
- **H2:** Em vetores L2-normalizados, `IndexFlatIP` (Cosseno) e `IndexFlatL2` (Euclidiana) produzirão rankings equivalentes.
- **H3:** Em índices aproximados (`IVFFlat` e `HNSW`), parâmetros restritivos (`nprobe=1`, `efSearch=4`) introduzirão perda de fidelidade ao índice exato e queda na qualidade de recuperação; para $N = 450$, `IndexFlatIP` oferece a melhor combinação entre exatidão (100%) e latência sub-milissegundo.
- **H4:** Falsos positivos na abordagem tradicional concentrar-se-ão em espécies com contorno e tonalidade verde semelhantes, enquanto erros residuais no DINOv2 ocorrerão em folhas morfologicamente próximas entre espécies irmãs.

### 3.2 Critério de Relevância e Base de Imagens

Utiliza-se a coleção padronizada *Swedish Leaf* em `data/catalog.db` e `data/images/` (**450 imagens indexadas**, 15 espécies botânicas com 30 imagens por classe) e consultas exclusivamente externas (`C:\swedish-leaf-queries`), conforme `RF08`. Uma imagem recuperada é considerada **relevante** ($\text{rel} = 1$) se, e somente se, sua categoria botânica coincidir com a categoria verdadeira da imagem de consulta externa. Esse critério objetivo reflete diretamente a utilidade prática do sistema e permite o cálculo rigoroso de métricas de Recuperação de Informação.

### 3.3 Variáveis, Fontes de Ruído e Métricas

- **Variáveis independentes:** abordagem (`traditional` vs. `deep`), métrica (`cosine` vs. `l2`), estrutura/parâmetros FAISS (`Flat`, `IVFFlat` com `nprobe ∈ {1, 2, 4, 8, 16}`, `HNSW` com `efSearch ∈ {4, 8, 16, 32, 64}`) e `top_k ∈ {1, 5, 10, 20}`.
- **Variáveis dependentes:** `Precision@K`, `Recall@K`, `F1@K`, `MAP@K`, `MRR`, `nDCG@K`, fidelidade ao exato (`ANN Recall@10 vs. Flat`), latência de busca (`mean`, `p50`, `p95` em ms), tempo de construção (`build_ms`) e tamanho em disco (`KB`).
- **Variáveis controladas:** mesma coleção indexada, mesmo conjunto de consultas externas, mesmos vetores extraídos pelas implementações reais e mesmo ambiente computacional.
- **Mitigação de ruído:** 5 passagens de *warm-up* descartadas seguidas de 50 repetições cronometradas com `time.perf_counter()` para estabilizar medições sub-milissegundo.

### 3.4 Protocolo de Execução Reproduzível

Todo o experimento é automatizado pelo script `experiments/ir/run_ir_experiments.py` (documentado em `docs/EXPERIMENTAL_DESIGN_IR.md`), que gera os arquivos CSV, o resumo consolidado JSON, o diagnóstico detalhado de erros (`analise_erros_ir.json`) e os gráficos estatísticos PNG em `experiments/ir/results/`.

---

## 4. RESULTADOS E DISCUSSÕES

### 4.1 Validação Funcional, Testes Automatizados e Integração Ponta a Ponta

Antes da execução da bateria experimental sobre a coleção *Swedish Leaf*, o módulo `FaissVectorIndex` foi validado por meio de uma suíte automatizada (`pytest`) composta por **22 testes** (todos aprovados), incluindo **9 testes específicos** em `backend/tests/test_faiss_index.py` cobrindo:
- ordenação decrescente de similaridade e atribuição sequencial de `rank` nas métricas **Cosseno (`IndexFlatIP`)** e **Euclidiana (`IndexFlatL2`)**;
- funcionamento de índices aproximados **`IndexIVFFlat`** e **`IndexHNSWFlat`** em ambas as métricas;
- persistência e recarga de arquivos `.faiss` e `.meta.json` (inclusive em caminhos com caracteres Unicode no Windows) com validação de integridade entre `ntotal` e mapeamento de UUIDs;
- rejeição de vetores não finitos (`NaN`/`Inf`), desalinhamento dimensional e inconsistência entre quantidade de `image_ids` e linhas da matriz;
- verificação de disponibilidade completa (`status: "ready"`) em `/api/v1/system/status` para todos os 5 componentes do sistema.

Em validação ponta a ponta real na API FastAPI (`POST /api/v1/collection/index` e `POST /api/v1/search` com imagem externa, `RF08`), observou-se o comportamento integrado das duas abordagens com `FAISS IndexFlatIP [Cosseno]` sobre uma coleção controlada de 3 classes distintas (`folha-verde`, `ret-azul`, `tri-verm`) consultada com exemplar externo da classe `folha-verde`:

| Abordagem | Dimensão | Extração (consulta) | Busca FAISS | Total Servidor | Top-1 Recuperado | Score Top-1 | Distância Top-1 |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: | :---: |
| Tradicional (Otsu+Hu/HSV) | 35D | 2,24 ms | 0,11 ms | 4,89 ms | `folha-verde` (correto) | 0,9095 | 0,0905 |
| Profunda (DINOv2 `vits14`) | 384D | 69,15 ms | 0,13 ms | 70,95 ms | `folha-verde` (correto) | 0,9999 | 0,0001 |

Após reinicialização completa do `AppContainer`, ambos os índices persistidos (`traditional.faiss` em 35D e `deep.faiss` em 384D) foram recarregados automaticamente em memória sem necessidade de reindexação. Observa-se já nesta validação inicial que o custo da busca vetorial no FAISS (~0,11–0,13 ms) representa menos de 0,2% da latência total da consulta DINOv2.

### 4.2 Qualidade da Recuperação por `top_k` e Métrica (Base *Swedish Leaf*)

> **[A PREENCHER APÓS EXECUÇÃO DE `experiments/ir/run_ir_experiments.py` COM A BASE `Swedish Leaf`]**
> - Inserir **Tabela 1** a partir de `experiments/ir/results/resultados_qualidade_topk.csv` (`Precision@K`, `Recall@K`, `F1@K`, `MAP@K`, `MRR`, `nDCG@K` para `K ∈ {1, 5, 10, 20}`, Tradicional vs. DINOv2, Cosseno vs. L2).
> - Inserir **Figura 2** (`experiments/ir/results/grafico_qualidade_topk.png`) e discutir a confirmação das hipóteses **H1** e **H2**.

### 4.3 Trade-off Qualidade × Velocidade entre Estruturas FAISS (`Flat`, `IVFFlat`, `HNSW`)

> **[A PREENCHER APÓS EXECUÇÃO DE `experiments/ir/run_ir_experiments.py`]**
> - Inserir **Tabela 2** a partir de `experiments/ir/results/resultados_indices_faiss.csv` (`ANN Recall@10`, `P@10`, `MAP@10`, `build_ms`, `search_mean_ms`, `p50`, `p95`, `disk_size_kb`).
> - Inserir **Figura 3** (`experiments/ir/results/grafico_indices_tradeoff.png`) e discutir a hipótese **H3**.

### 4.4 Desempenho por Classe e Diagnóstico de Erros (Falsos Positivos e Falsos Negativos)

> **[A PREENCHER APÓS EXECUÇÃO DE `experiments/ir/run_ir_experiments.py`]**
> - Inserir **Figura 4** (`experiments/ir/results/grafico_desempenho_classes.png`) e resumo de `experiments/ir/results/resultados_por_classe.csv`.
> - Analisar os principais pares de confusão no Top-5 e os casos de falsos negativos no Top-10 registrados em `experiments/ir/results/analise_erros_ir.json` (hipótese **H4**).

---

## 5. VANTAGENS, LIMITAÇÕES E SUGESTÕES DE MELHORIA

- **Vantagens da solução implementada:**
  1. Integração limpa e desacoplada via `BaseVectorIndex`, suportando simultaneamente as duas abordagens (`35D` e `384D`) sem duplicação de código.
  2. Busca exata por similaridade do cosseno (`IndexFlatIP` + normalização L2) como padrão de produção, eliminando perda de revocação na fase de indexação e preservando latência muito baixa.
  3. Persistência resiliente em disco (`.faiss` + `.meta.json`) com validação de integridade na recarga automática do servidor.
  4. Flexibilidade experimental com suporte nativo a `IndexFlatL2`, `IndexIVFFlat` e `IndexHNSWFlat` diretamente na mesma classe.
- **Limitações identificadas:**
  1. Reindexação completa (`reset` + `add`) ao atualizar a coleção, sem inserção/remoção incremental via `IndexIDMap2`.
  2. Em cenários com dezenas ou centenas de milhares de imagens, o índice `Flat` escala linearmente em tempo de busca ($O(N \cdot D)$), exigindo migração para `IVF` ou `HNSW` calibrados.
  3. A qualidade final do ranking no FAISS permanece limitada pela discriminabilidade do espaço vetorial fornecido pelo extrator (sobretudo na abordagem tradicional de 35 dimensões).
- **Sugestões de melhoria:**
  1. Adotar `faiss.IndexIDMap2` ou política de compactação incremental para permitir adicionar/remover imagens individuais sem reconstruir todo o índice.
  2. Explorar técnicas de *re-ranking* híbrido (combinando similaridade de embeddings DINOv2 com atributos explícitos de forma/cor ou expansão de consulta *Query Expansion*) para reduzir confusões entre espécies muito próximas.
  3. Selecionar automaticamente a estrutura de índice com base no porte da coleção ($N < 10.000 \rightarrow$ `IndexFlatIP`; $N \ge 10.000 \rightarrow$ `IndexHNSWFlat` ou `IndexIVFFlat` com `nlist` proporcional a $\sqrt{N}$).

---

## 6. CONCLUSÃO

O módulo de indexação e recuperação vetorial baseado em FAISS (`FaissVectorIndex`) foi projetado, implementado e integrado à arquitetura cliente-servidor do sistema CBIR, atendendo aos requisitos `RF05`, `RF06`, `RN02` e `RN06`. A definição formal de métricas de similaridade, persistência com mapeamento de identificadores e suporte a múltiplas estruturas de índice possibilita não apenas a operação completa da aplicação web, mas também a condução rigorosa e reproduzível de experimentos comparativos entre as abordagens tradicional e profunda. `[Conclusão numérica final a ser completada após a execução da bateria experimental sobre a base Swedish Leaf.]`

---

## REFERÊNCIAS

ASSOCIAÇÃO BRASILEIRA DE NORMAS TÉCNICAS. **ABNT NBR 10719**: Informação e documentação — Relatório técnico e/ou científico — Apresentação. Rio de Janeiro: ABNT, 2015.

BAEZA-YATES, R.; RIBEIRO-NETO, B. **Modern Information Retrieval: The Concepts and Technology behind Search**. 2. ed. Harlow: Addison-Wesley, 2011.

DOUZE, M. et al. **The Faiss library**. arXiv preprint arXiv:2401.08281, 2024. Disponível em: https://github.com/facebookresearch/faiss. Acesso em: 09 dez. 2026.

MANNING, C. D.; RAGHAVAN, P.; SCHÜTZE, H. **Introduction to Information Retrieval**. Cambridge: Cambridge University Press, 2008.

OQUAB, M. et al. **DINOv2: Learning Robust Visual Features without Supervision**. Transactions on Machine Learning Research, 2024. Disponível em: https://github.com/facebookresearch/dinov2. Acesso em: 09 dez. 2026.

SÖDERKVIST, O. **Computer Vision Classification of Leaves from Swedish Trees**. Linköping University, 2001. Disponível em: https://www.cvl.isy.liu.se/en/research/datasets/swedish-leaf/. Acesso em: 09 dez. 2026.
