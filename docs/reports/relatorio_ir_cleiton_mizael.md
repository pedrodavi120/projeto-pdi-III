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

Este relatório técnico documenta o projeto, a implementação da indexação vetorial com a biblioteca FAISS (*Facebook AI Similarity Search*), a definição das medidas de similaridade e o desenho experimental para avaliação da qualidade e do desempenho de recuperação na tarefa de **identificação de imagens (instâncias)** em um sistema de Recuperação de Informação por Imagem (*Content-Based Image Retrieval* — CBIR). O módulo `FaissVectorIndex` foi integrado à arquitetura cliente-servidor para atender de forma unificada às abordagens tradicional de Processamento Digital de Imagens (35 dimensões) e profunda com DINOv2 (384 dimensões), oferecendo persistência em disco (`.faiss` e `.meta.json`), busca exata (`IndexFlatIP` e `IndexFlatL2`) e suporte a índices aproximados (`IndexIVFFlat` e `IndexHNSWFlat`). O protocolo experimental avalia a identificação exata da imagem correspondente sobre a coleção *Swedish Leaf* (450 imagens únicas) por meio de duas métricas principais de Recuperação de Informação — **`Recall@K`** (`K ∈ {1, 5, 10, 20}`) e **`MRR`** (*Mean Reciprocal Rank*) —, além da latência de consulta e do diagnóstico de falsos positivos e falsos negativos.

**Palavras-chave:** Recuperação de Informação por Imagem. Identificação de Instâncias. FAISS. Indexação Vetorial. Similaridade do Cosseno. Recall@K. MRR. DINOv2.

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
   3.3 Escolha e Justificativa das Duas Métricas de Qualidade (`Recall@K` e `MRR`)  
   3.4 Variáveis, Fontes de Ruído e Protocolo de Execução  
4. Resultados e Discussões  
   4.1 Validação Funcional, Testes Automatizados e Integração Ponta a Ponta  
   4.2 Qualidade da Identificação por `top_k`, Métrica e Cenário  
   4.3 Trade-off Qualidade × Velocidade entre Estruturas FAISS  
   4.4 Diagnóstico de Erros (Falsos Positivos e Falsos Negativos)  
5. Vantagens, Limitações e Sugestões de Melhoria  
6. Conclusão  
Referências  

---

## 1. INTRODUÇÃO

Em sistemas de Recuperação de Informação por Imagem (CBIR) voltados à **identificação de imagens**, a qualidade percebida pelo usuário depende tanto da capacidade discriminativa dos vetores visuais extraídos quanto da forma como esses vetores são indexados, comparados e ranqueados para localizar exatamente a imagem correspondente na coleção. No escopo do Projeto da Unidade III da disciplina TAD0018 (EAJ/UFRN), o sistema compara duas representações complementares — uma abordagem tradicional de Processamento Digital de Imagens (PDI) e uma abordagem profunda baseada no modelo pré-treinado DINOv2 — utilizando obrigatoriamente a biblioteca **FAISS** para indexação e busca por similaridade (`RN02`).

No contexto da equipe, cabe ao **Engenheiro de Recuperação de Informação** projetar e implementar o módulo de indexação vetorial, definir as métricas de similaridade e estruturas de índice empregadas em ambas as abordagens, estabelecer o critério formal de relevância na identificação de instâncias e conduzir a avaliação experimental da qualidade e velocidade das consultas, incluindo o diagnóstico de erros de recuperação. Este relatório segue as diretrizes da norma ABNT NBR 10719.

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

Avaliar a qualidade da recuperação na **identificação de instâncias** e a velocidade das consultas nas abordagens tradicional e profunda, medindo o efeito da representação visual, da métrica de similaridade, da estrutura de índice FAISS e do parâmetro `top_k`, além de mapear os cenários em que a imagem-alvo deixa de ser recuperada ou imagens incorretas ocupam o topo do ranking.

- **H1:** A abordagem profunda (DINOv2, 384D) superará consistentemente a abordagem tradicional (35D) em `Recall@K` e `MRR` nos cenários com variações geométricas e fotométricas, enquanto a abordagem tradicional poderá apresentar desempenho competitivo sob borramento e ruído moderado.
- **H2:** Em vetores L2-normalizados, `IndexFlatIP` (Cosseno) e `IndexFlatL2` (Euclidiana) produzirão rankings equivalentes, resultando nos mesmos valores de `Recall@K` e `MRR`.
- **H3:** Em índices aproximados (`IVFFlat` e `HNSW`), parâmetros restritivos (`nprobe=1`, `efSearch=4`) introduzirão perda de fidelidade ao índice exato, causando falsos negativos e queda no `MRR`; para $N = 450$, `IndexFlatIP` oferece a melhor combinação entre exatidão (100%) e latência sub-milissegundo.
- **H4:** Falsos positivos na abordagem tradicional concentrar-se-ão em consultas com alteração de iluminação/contraste ou rotação, enquanto falhas no DINOv2 tenderão a ocorrer sob ruído fino ou na combinação de distorções com índices aproximados de baixa exploração.

### 3.2 Critério de Relevância e Base de Imagens

Em alinhamento direto com o Engenheiro de PDI, utiliza-se a coleção padronizada *Swedish Leaf* em `data/catalog.db` e `data/images/` com **450 imagens únicas** (JPEG até 512 pixels no lado maior). Para a avaliação de identificação, selecionam-se **30 imagens de referência** distribuídas uniformemente ao longo da coleção e geram-se, em memória (sem inserção na coleção, atendendo a `RF08`), **6 cenários realistas de consulta externa** por instância (recompressão JPEG, escala 0,80×, rotação 20°, variação de brilho/contraste, borramento 3×3 + ruído $\sigma=15$ e cenário combinado), totalizando **180 consultas externas de identificação**.

Uma imagem recuperada $d_i$ é considerada **relevante** ($\text{rel}(q, d_i) = 1$) se, e somente se, seu identificador único (`image_id`) coincidir exatamente com o da imagem-alvo $d^*$ que originou a consulta externa (`id(d_i) == id(d^*)`), havendo exatamente **1 imagem relevante por consulta** ($R_q = 1$).

### 3.3 Escolha e Justificativa das Duas Métricas de Qualidade (`Recall@K` e `MRR`)

Adotam-se **exatamente duas métricas principais** de qualidade da recuperação:

1. **`Recall@K` (Taxa de Identificação Top-K / `Hit@K`), para $K \in \{1, 5, 10, 20\}$:** percentual de consultas em que a imagem exata (`target_image_id`) aparece entre as $K$ primeiras posições retornadas pelo FAISS.
2. **`MRR` (*Mean Reciprocal Rank*, corte até $K = 20$):** média do inverso da posição do primeiro (e único) acerto relevante ($\frac{1}{\text{rank}}$), diferenciando objetivamente se a instância correta foi recuperada em 1º lugar ($1{,}00$), 2º ($0{,}50$) ou 5º ($0{,}20$).

**Justificativa frente à `Precision@K`:** na tarefa de identificação de instância única ($R_q = 1$), a métrica `Precision@K` fica matematicamente limitada ao teto $1/K$ (no máximo $0{,}20$ para $K=5$ e $0{,}10$ para $K=10$, pois $\text{Precision@K} = \text{Recall@K} / K$), dificultando a leitura comparativa conforme `top_k` cresce. Em contrapartida, `Recall@K` varia sempre de $0\%$ a $100\%$, coincide exatamente com `Precision@1` quando $K = 1$ e alinha-se diretamente às taxas Top-1 e Top-5 avaliadas no relatório de PDI.

### 3.4 Variáveis, Fontes de Ruído e Protocolo de Execução

- **Variáveis independentes:** abordagem (`traditional` vs. `deep`), métrica (`cosine` vs. `l2`), estrutura/parâmetros FAISS (`Flat`, `IVFFlat` com `nprobe ∈ {1, 2, 4, 8, 16}`, `HNSW` com `efSearch ∈ {4, 8, 16, 32, 64}`), `top_k ∈ {1, 5, 10, 20}` e cenário de consulta externa.
- **Variáveis dependentes:** `Recall@K` ($K \in \{1, 5, 10, 20\}$), `MRR`, fidelidade estrutural ao índice exato (`ANN Fidelity@10`), latência de busca (`mean`, `p50`, `p95` em ms), tempo de construção (`build_ms`) e tamanho em disco (`KB`).
- **Variáveis controladas e mitigação de ruído:** mesma coleção indexada de 450 imagens, mesmas 180 consultas externas determinísticas (`seed=42`, preenchimento de bordas pela mediana original), 5 baterias de *warm-up* descartadas e 30 repetições cronometradas com `time.perf_counter()`.
- **Execução reproduzível:** automatizada por `experiments/ir/run_ir_experiments.py` (documentado em `docs/EXPERIMENTAL_DESIGN_IR.md`), gerando CSVs, JSONs (`analise_erros_ir.json`, `resumo_ir.json`) e gráficos PNG em `experiments/ir/results/`.

---

## 4. RESULTADOS E DISCUSSÕES

### 4.1 Validação Funcional, Testes Automatizados e Integração Ponta a Ponta

Antes da execução da bateria experimental sobre a coleção *Swedish Leaf*, o módulo `FaissVectorIndex` foi validado por meio de uma suíte automatizada (`pytest`) composta por **22 testes** (todos aprovados), incluindo **9 testes específicos** em `backend/tests/test_faiss_index.py` cobrindo:
- ordenação decrescente de similaridade e atribuição sequencial de `rank` nas métricas **Cosseno (`IndexFlatIP`)** e **Euclidiana (`IndexFlatL2`)**;
- funcionamento de índices aproximados **`IndexIVFFlat`** e **`IndexHNSWFlat`** em ambas as métricas;
- persistência e recarga de arquivos `.faiss` e `.meta.json` (inclusive em caminhos com caracteres Unicode no Windows) com validação de integridade entre `ntotal` e mapeamento de UUIDs;
- rejeição de vetores não finitos (`NaN`/`Inf`), desalinhamento dimensional e inconsistência entre quantidade de `image_ids` e linhas da matriz;
- verificação de disponibilidade completa (`status: "ready"`) em `/api/v1/system/status` para todos os 5 componentes do sistema.

Em validação ponta a ponta real na API FastAPI (`POST /api/v1/collection/index` e `POST /api/v1/search` com imagem externa, `RF08`), observou-se o comportamento integrado das duas abordagens com `FAISS IndexFlatIP [Cosseno]` sobre uma coleção controlada de 3 instâncias distintas (`folha-verde`, `ret-azul`, `tri-verm`) consultada com exemplar externo da instância `folha-verde`:

| Abordagem | Dimensão | Extração (consulta) | Busca FAISS | Total Servidor | Top-1 Recuperado | Score Top-1 | Distância Top-1 |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: | :---: |
| Tradicional (Otsu+Hu/HSV) | 35D | 2,24 ms | 0,11 ms | 4,89 ms | `folha-verde` (correto) | 0,9095 | 0,0905 |
| Profunda (DINOv2 `vits14`) | 384D | 69,15 ms | 0,13 ms | 70,95 ms | `folha-verde` (correto) | 0,9999 | 0,0001 |

Após reinicialização completa do `AppContainer`, ambos os índices persistidos (`traditional.faiss` em 35D e `deep.faiss` em 384D) foram recarregados automaticamente em memória sem necessidade de reindexação. Observa-se já nesta validação inicial que o custo da busca vetorial no FAISS (~0,11–0,13 ms) representa menos de 0,2% da latência total da consulta DINOv2.

### 4.2 Qualidade da Identificação por `top_k`, Métrica e Cenário (Base *Swedish Leaf*)

Os experimentos foram executados em ambiente controlado (`Python 3.12.10`, `faiss-cpu 1.16.1`, `Windows 11`), avaliando **180 consultas externas de identificação** (30 instâncias de referência × 6 cenários realistas) sobre a coleção indexada de **450 imagens únicas**.

![Qualidade da Identificação — Recall@K e MRR](../../experiments/ir/results/grafico_qualidade_identificacao.png)

**Tabela 1 — Qualidade global de identificação (`Recall@K` e `MRR`) e latência de busca no índice exato (`Flat`)**

| Abordagem | Dimensão | Métrica FAISS | Recall@1 (%) | Recall@5 (%) | Recall@10 (%) | Recall@20 (%) | MRR | Busca Média (ms) | p50 (ms) | p95 (ms) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Tradicional | 35D | Cosseno (`IndexFlatIP`) | 75,56% | 81,67% | 83,89% | 87,22% | 0,7849 | 0,0331 | 0,0287 | 0,0439 |
| Tradicional | 35D | Euclidiana (`IndexFlatL2`) | 75,56% | 81,67% | 83,89% | 87,22% | 0,7849 | 0,0271 | 0,0266 | 0,0290 |
| Profunda (DINOv2) | 384D | Cosseno (`IndexFlatIP`) | **89,44%** | **97,78%** | **99,44%** | **100,00%** | **0,9287** | 0,0459 | 0,0441 | 0,0574 |
| Profunda (DINOv2) | 384D | Euclidiana (`IndexFlatL2`) | **89,44%** | **97,78%** | **99,44%** | **100,00%** | **0,9287** | 0,0448 | 0,0438 | 0,0473 |

Os resultados da Tabela 1 e da Figura 2 confirmam integralmente as hipóteses **H1** e **H2**:
- **Superioridade global do DINOv2 (H1):** a representação profunda superou a tradicional em todos os cortes, com ganho de **+13,88 pontos percentuais** em `Recall@1` (89,44% vs. 75,56%), **+16,11 p.p.** em `Recall@5` (97,78% vs. 81,67%) e **+0,1438** em `MRR` (0,9287 vs. 0,7849), atingindo **100,00% de identificação até o Top-20** (contra 87,22% da tradicional).
- **Equivalência exata entre Cosseno e Euclidiana L2 (H2):** como ambas as abordagens produzem vetores unitários ($\|u\|_2 = \|v\|_2 = 1$), `IndexFlatIP` e `IndexFlatL2` obtiveram resultados **numericamente idênticos** em `Recall@1`, `Recall@5`, `Recall@10`, `Recall@20` e `MRR` até a quarta casa decimal, validando empiricamente a relação $\|u - v\|_2^2 = 2 - 2\langle u, v\rangle$.

![Desempenho por Cenário de Consulta Externa](../../experiments/ir/results/grafico_desempenho_cenarios.png)

**Tabela 2 — `Recall@K` e `MRR` discriminados por cenário de consulta externa (`FAISS IndexFlatIP — Cosseno`)**

| Cenário de Consulta (30 consultas/cenário) | Trad. R@1 | Trad. R@5 | Trad. R@10 | Trad. MRR | DINOv2 R@1 | DINOv2 R@5 | DINOv2 R@10 | DINOv2 MRR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Recompressão JPEG (`jpeg_q75`) | 100,00% | 100,00% | 100,00% | 1,0000 | 100,00% | 100,00% | 100,00% | 1,0000 |
| Escala moderada (`escala_0.80x`) | 86,67% | 86,67% | 86,67% | 0,8667 | **100,00%** | **100,00%** | **100,00%** | **1,0000** |
| Rotação moderada (`rotacao_20deg`) | **93,33%** | 93,33% | 93,33% | **0,9333** | 76,67% | **96,67%** | **100,00%** | 0,8448 |
| Iluminação e contraste (`brilho_+25_contraste_0.85`) | 40,00% | 56,67% | 63,33% | 0,4908 | **100,00%** | **100,00%** | **100,00%** | **1,0000** |
| Borramento + ruído (`gauss3_ruido15`) | **86,67%** | 93,33% | 93,33% | **0,9000** | 76,67% | **96,67%** | **96,67%** | 0,8438 |
| Combinado (`12°, 0.9x, +15, σ=8`) | 46,67% | 60,00% | 66,67% | 0,5184 | **83,33%** | **93,33%** | **100,00%** | **0,8835** |

A análise estratificada por cenário (Tabela 2 e Figura 3) revela nuances importantes que complementam diretamente o relatório de PDI:
- **Forte vulnerabilidade fotométrica da abordagem tradicional:** em `brilho_+25_contraste_0.85`, a tradicional caiu para `Recall@1 = 40,00%` (`MRR = 0,4908`), e no cenário `combinado` caiu para `46,67%` (`MRR = 0,5184`), enquanto o DINOv2 manteve **100,00%** sob variação de brilho/contraste e **83,33% em Top-1 / 100,00% em Top-10** no combinado.
- **Vantagem pontual da tradicional em Top-1 sob rotação leve e ruído:** em `rotacao_20deg` (`93,33%` vs. `76,67%` em `Recall@1`) e `gauss3_ruido15` (`86,67%` vs. `76,67%`), a tradicional superou o DINOv2 na primeira posição porque os Momentos de Hu são invariantes a rotações moderadas e o filtro Gaussiano 5×5 + morfologia absorve ruído fino; contudo, já em `Recall@5` o DINOv2 ultrapassa a tradicional em ambos os cenários (`96,67%` vs. `93,33%`), recuperando quase todas as instâncias no topo do ranking.

### 4.3 Trade-off Qualidade × Velocidade entre Estruturas FAISS (`Flat`, `IVFFlat`, `HNSW`)

![Trade-off Qualidade (MRR) vs. Latência por Estrutura FAISS](../../experiments/ir/results/grafico_indices_tradeoff.png)

**Tabela 3 — Comparativo de estruturas e parâmetros FAISS (Tradicional 35D e DINOv2 384D)**

| Abordagem | Configuração FAISS | Construção (ms) | Disco (KB) | Busca Média (ms) | p95 (ms) | Fidelidade@10 | Recall@1 | Recall@5 | MRR |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Tradicional | `FlatIP (Cos)` | **0,07** | **81,57** | 0,0343 | 0,0605 | **100,00%** | 75,56% | 81,67% | 0,7849 |
| Tradicional | `FlatL2 (L2)` | **0,05** | **81,57** | **0,0297** | 0,0558 | **100,00%** | 75,56% | 81,67% | 0,7849 |
| Tradicional | `IVF (nlist=16, np=1)` | 2,08 | 87,50 | 0,0335 | 0,0642 | 86,67% | 76,11% | 83,33% | 0,7949 |
| Tradicional | `IVF (nlist=16, np=4)` | 0,72 | 87,50 | 0,0321 | 0,0447 | 99,78% | 75,56% | 81,67% | 0,7849 |
| Tradicional | `IVF (nlist=16, np=8)` | 0,96 | 87,50 | 0,0338 | 0,0534 | 100,00% | 75,56% | 81,67% | 0,7849 |
| Tradicional | `HNSW (M=16, ef=4)` | 5,74 | 144,80 | 0,0367 | 0,0516 | 91,78% | 75,56% | 81,67% | 0,7830 |
| Tradicional | `HNSW (M=16, ef=16)` | 5,42 | 144,80 | 0,0350 | 0,0466 | 100,00% | 75,56% | 81,67% | 0,7849 |
| Tradicional | `HNSW (M=16, ef=64)` | 5,21 | 144,80 | 0,0432 | 0,0580 | 100,00% | 75,56% | 81,67% | 0,7849 |
| DINOv2 | `FlatIP (Cos)` | **0,30** | **695,04** | 0,0459 | 0,0554 | **100,00%** | **89,44%** | **97,78%** | **0,9287** |
| DINOv2 | `FlatL2 (L2)` | **0,17** | **695,04** | 0,0458 | 0,0527 | **100,00%** | **89,44%** | **97,78%** | **0,9287** |
| DINOv2 | `IVF (nlist=16, np=1)` | 15,43 | 722,78 | 0,0397 | 0,0505 | 94,28% | 88,89% | 96,67% | 0,9209 |
| DINOv2 | `IVF (nlist=16, np=2)` | 2,48 | 722,78 | 0,0400 | 0,0594 | 99,67% | 89,44% | 97,78% | 0,9287 |
| DINOv2 | `IVF (nlist=16, np=8)` | 2,47 | 722,78 | 0,0435 | 0,0647 | 100,00% | 89,44% | 97,78% | 0,9287 |
| DINOv2 | `IVF (nlist=16, np=16)` | 2,53 | 722,78 | 0,0543 | 0,0755 | 100,00% | 89,44% | 97,78% | 0,9287 |
| DINOv2 | `HNSW (M=16, ef=4)` | 9,22 | 758,27 | **0,0370** | 0,0499 | 92,22% | 86,11% | 94,44% | 0,8956 |
| DINOv2 | `HNSW (M=16, ef=8)` | 9,30 | 758,27 | 0,0372 | 0,0502 | 98,78% | 89,44% | 97,78% | 0,9287 |
| DINOv2 | `HNSW (M=16, ef=32)` | 9,43 | 758,27 | 0,0415 | 0,0450 | 100,00% | 89,44% | 97,78% | 0,9287 |
| DINOv2 | `HNSW (M=16, ef=64)` | 9,55 | 758,27 | 0,0526 | 0,0662 | 100,00% | 89,44% | 97,78% | 0,9287 |

Os dados da Tabela 3 e da Figura 4 confirmam a hipótese **H3**:
- **Perda de qualidade em parâmetros aproximados restritivos (DINOv2):** em `HNSW efSearch=4`, a fidelidade ao índice exato caiu para **92,22%**, reduzindo `Recall@1` de 89,44% para **86,11%**, `Recall@5` de 97,78% para **94,44%** e `MRR` de 0,9287 para **0,8956** (com ganho marginal de apenas `0,009 ms` frente ao `FlatIP`). De modo similar, `IVF nprobe=1` reduziu a fidelidade para **94,28%** e o `MRR` para **0,9209**. A partir de `nprobe ≥ 8` ou `efSearch ≥ 32`, a fidelidade volta a **100,00%**, mas com maior custo de construção (até 15,4 ms no IVF e 9,6 ms no HNSW) e maior uso de disco (723–758 KB vs. 695 KB no `FlatIP`).
- **Efeito particular no `IVF nprobe=1` tradicional:** a fidelidade caiu para **86,67%** (perda de 13,3% dos vizinhos reais do índice exato), mas o `MRR` oscilou levemente para `0,7949` porque, ao visitar apenas 1 célula de Voronoi, alguns falsos positivos concentrados em células vizinhas deixaram de competir no topo — efeito estatístico isolado que não compensa a perda estrutural de revocação.
- **Justificativa da configuração de produção:** em $N = 450$, `IndexFlatIP` reúne o menor tempo de construção (`0,07 ms` / `0,30 ms`), menor tamanho em disco (`81,6 KB` / `695,0 KB`), **100% de fidelidade** e busca sub-milissegundo (`0,034 ms` / `0,046 ms`).

### 4.4 Diagnóstico de Erros (Falsos Positivos e Falsos Negativos)

A inspeção detalhada de `experiments/ir/results/analise_erros_ir.json` confirma a hipótese **H4** e evidencia causas distintas de falha entre as duas abordagens:

- **Abordagem Tradicional (35D):** apresentou **44 falhas no Top-1** (24,4% das 180 consultas), **33 falsos negativos fora do Top-5**, **29 fora do Top-10** e **23 fora do Top-20** (`Recall@20 = 87,22%`). As falhas no Top-1 concentraram-se em **`brilho_+25_contraste_0.85` (18 falhas)** e **`combinado` (16 falhas)**, seguidas por `escala_0.80x` (4), `gauss3_ruido15` (4) e `rotacao_20deg` (2).
  - *Padrão dos falsos positivos:* nos piores casos (como as imagens `210f5470-...jpg` e `5dded37f-...jpg` sob alteração de brilho/contraste e `00041167-...jpg` no cenário combinado), a instância-alvo desapareceu do Top-20 (`target_rank = null`), enquanto outras folhas distintas ocuparam o Top-5 com *scores* de cosseno artificialmente elevados (**0,9984 a 0,9997**). Isso ocorre porque o aumento de brilho/redução de contraste desloca o limiar de Otsu e o histograma HSV, colapsando diferentes folhas para regiões muito próximas no espaço de 35 dimensões.
- **Abordagem Profunda — DINOv2 (384D):** registrou apenas **19 falhas no Top-1** (10,6%), caindo drasticamente para **4 falsos negativos fora do Top-5**, **apenas 1 fora do Top-10** e **0 fora do Top-20** (`Recall@20 = 100,00%`). Não houve **nenhum erro** em `jpeg_q75`, `escala_0.80x` ou `brilho_+25_contraste_0.85`. As 19 falhas no Top-1 dividiram-se entre **`gauss3_ruido15` (7)**, **`rotacao_20deg` (7)** e **`combinado` (5)**.
  - *Padrão dos falsos positivos:* mesmo nos piores casos do DINOv2, a instância correta permaneceu próxima ao topo e com margem de *score* muito estreita frente aos falsos positivos. O pior caso absoluto ocorreu com `d1772d2c-...jpg` sob `gauss3_ruido15` (recuperada na posição **#16**, `score = 0,9018`, atrás do falso positivo #1 `e3255cd5-...jpg` com `score = 0,9210` — diferença de apenas `0,0192`); no cenário `combinado`, o pior caso (`7b8c6019-...jpg`) apareceu na posição **#9** (`score = 0,8778` vs. `0,9033` no #1). Isso demonstra que, ao contrário do colapso severo observado no espaço de 35D, o espaço de 384D do DINOv2 preserva a vizinhança semântica da folha mesmo sob degradação.

---

## 5. VANTAGENS, LIMITAÇÕES E SUGESTÕES DE MELHORIA

- **Vantagens da solução implementada:**
  1. Integração limpa e desacoplada via `BaseVectorIndex`, suportando simultaneamente as duas abordagens (`35D` e `384D`) sem duplicação de código.
  2. Busca exata por similaridade do cosseno (`IndexFlatIP` + normalização L2) como padrão de produção, eliminando perda de revocação na fase de indexação e preservando latência sub-milissegundo.
  3. Persistência resiliente em disco (`.faiss` + `.meta.json`) com validação de integridade na recarga automática do servidor.
  4. Flexibilidade experimental com suporte nativo a `IndexFlatL2`, `IndexIVFFlat` e `IndexHNSWFlat` diretamente na mesma classe.
- **Limitações identificadas:**
  1. Reindexação completa (`reset` + `add`) ao atualizar a coleção, sem inserção/remoção incremental via `IndexIDMap2`.
  2. Em cenários com dezenas ou centenas de milhares de imagens, o índice `Flat` escala linearmente em tempo de busca ($O(N \cdot D)$), exigindo migração para `IVF` ou `HNSW` calibrados.
  3. A taxa de identificação final no FAISS depende diretamente da robustez do espaço vetorial fornecido pelo extrator (sobretudo na abordagem tradicional de 35 dimensões diante de variações de iluminação e rotação).
- **Sugestões de melhoria:**
  1. Adotar `faiss.IndexIDMap2` ou política de compactação incremental para permitir adicionar/remover imagens individuais sem reconstruir todo o índice.
  2. Explorar técnicas de *re-ranking* híbrido (combinando similaridade de embeddings DINOv2 com atributos explícitos de forma/cor ou expansão de consulta *Query Expansion*) para desempatar instâncias visualmente muito próximas.
  3. Selecionar automaticamente a estrutura de índice com base no porte da coleção ($N < 10.000 \rightarrow$ `IndexFlatIP`; $N \ge 10.000 \rightarrow$ `IndexHNSWFlat` ou `IndexIVFFlat` com `nlist` proporcional a $\sqrt{N}$).

---

## 6. CONCLUSÃO

O módulo de indexação e recuperação vetorial baseado em FAISS (`FaissVectorIndex`) foi projetado, implementado, testado (22/22 testes automatizados aprovados) e integrado à arquitetura cliente-servidor do sistema CBIR, atendendo integralmente aos requisitos `RF05`, `RF06`, `RN02` e `RN06` na tarefa de identificação de imagens.

Os experimentos reproduzíveis executados sobre a coleção de 450 imagens únicas e 180 consultas externas demonstraram quantitativamente que: (1) a abordagem profunda com DINOv2 (384D) superou a abordagem tradicional (35D) em todas as métricas globais (`Recall@1` de **89,44%** vs. **75,56%**, `Recall@5` de **97,78%** vs. **81,67%**, `Recall@20` de **100,00%** vs. **87,22%** e `MRR` de **0,9287** vs. **0,7849**), embora a abordagem tradicional tenha mantido vantagem pontual em Top-1 sob rotação leve (20°) e ruído/borramento moderado; (2) para vetores L2-normalizados, `IndexFlatIP` (Cosseno) e `IndexFlatL2` (Euclidiana) produzem rankings matematicamente equivalentes; e (3) no porte da coleção avaliada ($N = 450$), o índice exato `IndexFlatIP` constitui a melhor escolha para produção, combinando **100% de fidelidade**, menor uso de disco (`81,6 KB` / `695,0 KB`), construção instantânea e latência média de busca abaixo de **0,05 ms**, evitando os falsos negativos observados em configurações restritivas de `IndexIVFFlat` e `IndexHNSWFlat`.

---

## REFERÊNCIAS

ASSOCIAÇÃO BRASILEIRA DE NORMAS TÉCNICAS. **ABNT NBR 10719**: Informação e documentação — Relatório técnico e/ou científico — Apresentação. Rio de Janeiro: ABNT, 2015.

BAEZA-YATES, R.; RIBEIRO-NETO, B. **Modern Information Retrieval: The Concepts and Technology behind Search**. 2. ed. Harlow: Addison-Wesley, 2011.

DOUZE, M. et al. **The Faiss library**. arXiv preprint arXiv:2401.08281, 2024. Disponível em: https://github.com/facebookresearch/faiss. Acesso em: 11 dez. 2026.

MANNING, C. D.; RAGHAVAN, P.; SCHÜTZE, H. **Introduction to Information Retrieval**. Cambridge: Cambridge University Press, 2008.

OQUAB, M. et al. **DINOv2: Learning Robust Visual Features without Supervision**. Transactions on Machine Learning Research, 2024. Disponível em: https://github.com/facebookresearch/dinov2. Acesso em: 11 dez. 2026.

SÖDERKVIST, O. **Computer Vision Classification of Leaves from Swedish Trees**. Linköping University, 2001. Disponível em: https://www.cvl.isy.liu.se/en/research/datasets/swedish-leaf/. Acesso em: 11 dez. 2026.
