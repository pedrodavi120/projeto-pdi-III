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

> **[A PREENCHER APÓS EXECUÇÃO DE `experiments/ir/run_ir_experiments.py` SOBRE A COLEÇÃO DE 450 IMAGENS EM `data/catalog.db`]**
> - Inserir **Tabela 1** a partir de `experiments/ir/results/resultados_qualidade_topk.csv` (`Recall@1`, `Recall@5`, `Recall@10`, `Recall@20` e `MRR` — Tradicional vs. DINOv2, Cosseno vs. L2).
> - Inserir **Figura 2** (`experiments/ir/results/grafico_qualidade_identificacao.png`) e **Figura 3** (`experiments/ir/results/grafico_desempenho_cenarios.png` + `resultados_por_cenario.csv`), discutindo as hipóteses **H1** e **H2**.

### 4.3 Trade-off Qualidade × Velocidade entre Estruturas FAISS (`Flat`, `IVFFlat`, `HNSW`)

> **[A PREENCHER APÓS EXECUÇÃO DE `experiments/ir/run_ir_experiments.py`]**
> - Inserir **Tabela 2** a partir de `experiments/ir/results/resultados_indices_faiss.csv` (`Recall@1`, `Recall@5`, `Recall@10`, `MRR`, `ann_fidelity_at_10`, `build_ms`, `search_mean_ms`, `p50`, `p95`, `disk_size_kb`).
> - Inserir **Figura 4** (`experiments/ir/results/grafico_indices_tradeoff.png`) e discutir a hipótese **H3**.

### 4.4 Diagnóstico de Erros (Falsos Positivos e Falsos Negativos)

> **[A PREENCHER APÓS EXECUÇÃO DE `experiments/ir/run_ir_experiments.py`]**
> - Analisar os casos de **falsos negativos** (instâncias-alvo ausentes do Top-1/Top-5/Top-10) e **falsos positivos** (imagens incorretas que superaram o *score* da imagem verdadeira no topo do ranking) registrados em `experiments/ir/results/analise_erros_ir.json` (hipótese **H4**).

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

O módulo de indexação e recuperação vetorial baseado em FAISS (`FaissVectorIndex`) foi projetado, implementado e integrado à arquitetura cliente-servidor do sistema CBIR, atendendo aos requisitos `RF05`, `RF06`, `RN02` e `RN06` na tarefa de identificação de imagens. A definição formal de métricas de similaridade, persistência com mapeamento de identificadores, suporte a múltiplas estruturas de índice e avaliação focada em `Recall@K` e `MRR` possibilita tanto a operação completa da aplicação web quanto a condução rigorosa e reproduzível de experimentos comparativos entre as abordagens tradicional e profunda. `[Conclusão numérica final a ser completada após a execução da bateria experimental sobre a coleção de 450 imagens.]`

---

## REFERÊNCIAS

ASSOCIAÇÃO BRASILEIRA DE NORMAS TÉCNICAS. **ABNT NBR 10719**: Informação e documentação — Relatório técnico e/ou científico — Apresentação. Rio de Janeiro: ABNT, 2015.

BAEZA-YATES, R.; RIBEIRO-NETO, B. **Modern Information Retrieval: The Concepts and Technology behind Search**. 2. ed. Harlow: Addison-Wesley, 2011.

DOUZE, M. et al. **The Faiss library**. arXiv preprint arXiv:2401.08281, 2024. Disponível em: https://github.com/facebookresearch/faiss. Acesso em: 11 dez. 2026.

MANNING, C. D.; RAGHAVAN, P.; SCHÜTZE, H. **Introduction to Information Retrieval**. Cambridge: Cambridge University Press, 2008.

OQUAB, M. et al. **DINOv2: Learning Robust Visual Features without Supervision**. Transactions on Machine Learning Research, 2024. Disponível em: https://github.com/facebookresearch/dinov2. Acesso em: 11 dez. 2026.

SÖDERKVIST, O. **Computer Vision Classification of Leaves from Swedish Trees**. Linköping University, 2001. Disponível em: https://www.cvl.isy.liu.se/en/research/datasets/swedish-leaf/. Acesso em: 11 dez. 2026.
