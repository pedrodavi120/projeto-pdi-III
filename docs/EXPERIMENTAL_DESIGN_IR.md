# Desenho Experimental — Engenheiro de Recuperação de Informação (Cleiton Mizael)

**Objetivo Geral (Seção 3.3 do Projeto):** avaliar a **qualidade da recuperação de imagens** e o **desempenho das consultas** no índice vetorial FAISS para as abordagens **Tradicional** (descritores de PDI — 35 dimensões) e **Profunda** (DINOv2 — 384 dimensões), investigando o critério de relevância, o impacto das medidas de similaridade e dos parâmetros de indexação/busca sobre a eficácia e a velocidade, além de diagnosticar casos de falsos positivos e falsos negativos.

---

## 1. Formulação das Hipóteses

- **H1 (Eficácia entre Representações):** A indexação dos embeddings profundos do DINOv2 (384D) proporcionará ganhos expressivos de `Precision@K`, `Recall@K`, `MAP@K`, `MRR` e `nDCG@K` em comparação aos descritores tradicionais de PDI (35D), pois captura semântica estrutural fina das folhas além de contornos e histogramas globais.
- **H2 (Equivalência Monotônica entre Cosseno e L2 em Vetores Unitários):** Como ambas as abordagens produzem vetores normalizados pela norma L2 ($\|u\|_2 = \|v\|_2 = 1$), a ordenação produzida pela similaridade do cosseno (`IndexFlatIP`) e pela distância Euclidiana (`IndexFlatL2`) será matematicamente equivalente ($\|u - v\|_2^2 = 2 - 2\langle u, v \rangle$), diferindo apenas na escala numérica do *score* exibido ao usuário.
- **H3 (Trade-off Qualidade × Velocidade em Índices FAISS):** Em índices aproximados (`IndexIVFFlat` e `IndexHNSWFlat`), valores baixos de `nprobe` ou `efSearch` reduzem a fidelidade em relação à busca exata (`IndexFlatIP`), causando perda de imagens relevantes (falsos negativos), enquanto valores maiores recuperam praticamente 100% da qualidade exata com custo de busca crescente; para coleções de centenas de imagens ($N \approx 450$), a busca exata (`IndexFlatIP`) já opera em frações de milissegundo e é a configuração mais recomendada para produção.
- **H4 (Perfil de Erros de Recuperação):** Falsos positivos na abordagem tradicional ocorrerão majoritariamente entre espécies de folhas com contorno/cor global parecidos (ex.: folhas lanceoladas ou elípticas de coloração verde semelhante), enquanto falhas residuais no DINOv2 ocorrerão em exemplares atípicos ou morfologicamente muito próximos entre classes irmãs.

---

## 2. Critério de Relevância e Base de Imagens

- **Base adotada:** subconjunto padronizado da coleção *Swedish Leaf* em `data/images/` e `data/catalog.db` (**450 imagens indexadas**, distribuídas uniformemente em **15 classes botânicas**, 30 imagens por classe) e conjunto separado de **imagens externas de consulta** em `C:\swedish-leaf-queries` (nunca inseridas na coleção, em conformidade com o requisito `RF08`).
- **Critério formal de relevância:** dada uma imagem de consulta externa $q$ pertencente à classe $c(q)$ e uma imagem recuperada $d_i$ na posição $i$ do ranking, define-se relevância binária:
  $$\text{rel}(q, d_i) = \begin{cases} 1, & \text{se } c(d_i) = c(q) \\ 0, & \text{caso contrário} \end{cases}$$
- **Justificativa:** no domínio de recuperação de espécies foliares (*Swedish Leaf*), o objetivo da aplicação é retornar ao usuário exemplares pertencentes à mesma espécie visual da folha consultada. O balanceamento de 30 imagens por classe permite avaliar `Recall@K` sem viés de desbalanceamento entre categorias.

---

## 3. Variáveis do Experimento

### 3.1 Variáveis Independentes (Manipuladas)
1. **Abordagem de representação:** `traditional` (35D, L2-normalizado) vs. `deep` (DINOv2 `dinov2_vits14`, 384D, L2-normalizado).
2. **Métrica de similaridade/distância no FAISS:**
   - Similaridade do Cosseno (`metric="cosine"`, `METRIC_INNER_PRODUCT` sobre vetores L2-normalizados);
   - Distância Euclidiana L2 (`metric="l2"`, `METRIC_L2`).
3. **Estrutura de índice e parâmetros de busca no FAISS:**
   - Busca exata: `flat` (`IndexFlatIP` / `IndexFlatL2`);
   - Índice invertido aproximado: `ivf_flat` (`nlist=16`, variando `nprobe` $\in \{1, 2, 4, 8, 16\}$);
   - Grafo hierárquico aproximado: `hnsw` (`M=16`, `efConstruction=40`, variando `efSearch` $\in \{4, 8, 16, 32, 64\}$).
4. **Quantidade de resultados retornados (`top_k`):** $K \in \{1, 5, 10, 20\}$.

### 3.2 Variáveis Dependentes (Medidas)
1. **Métricas de qualidade da recuperação:**
   - **Precision@K (P@K):** proporção de imagens relevantes entre as $K$ primeiras recuperadas;
   - **Recall@K (R@K):** proporção do total de imagens relevantes da classe ($R_q = 30$) recuperadas até a posição $K$;
   - **MAP@K (Mean Average Precision até K):** média da precisão média (*Average Precision*) considerando a posição de cada acerto no ranking;
   - **MRR (Mean Reciprocal Rank):** média do inverso da posição do primeiro resultado relevante;
   - **nDCG@K:** ganho cumulativo descontado normalizado, penalizando resultados relevantes posicionados mais abaixo no ranking;
   - **Fidelidade ao Exato (ANN Recall@10 vs. Flat):** interseção percentual entre os top-10 retornados por índices aproximados (`IVFFlat`/`HNSW`) e os top-10 da busca exata (`Flat`).
2. **Métricas de desempenho computacional do índice:**
   - **Latência de busca vetorial ($T_{search}$):** média, mediana (p50) e percentil p95 em milissegundos (ms);
   - **Tempo de construção/treinamento do índice ($T_{build}$, ms);**
   - **Tamanho do índice persistido em disco (KB),** somando `.faiss` + `.meta.json`.
3. **Diagnóstico de erros:**
   - Taxas por classe, matriz de confusão de falsos positivos (classe da consulta vs. classe incorreta recuperada) e listagem dos piores casos (falsos positivos no top-5 e falsos negativos não recuperados no top-10).

### 3.3 Variáveis Controladas
- Mesma coleção indexada (`data/catalog.db` + `data/images/`, 450 imagens) e mesmas imagens externas de consulta para todas as configurações.
- Mesmos vetores de entrada pré-extraídos pelas implementações reais `TraditionalFeatureExtractor` e `DinoV2FeatureExtractor` (garantindo RN07).
- Mesmo hardware, processo Python e versão do `faiss-cpu`.

### 3.4 Fontes de Ruído e Mitigação
| Fonte de Ruído | Estratégia de Mitigação |
| :--- | :--- |
| *Warm-up* de cache de CPU e estruturas internas do FAISS | Executar bateria inicial de aquecimento descartada antes da cronometragem formal. |
| Flutuações do escalonador do SO em tempos sub-milissegundo | Repetir a bateria de busca ($R = 50$ passagens por configuração) com `time.perf_counter()` e reportar média, p50 e p95. |
| Aleatoriedade no treinamento do k-means do `IndexIVFFlat` | Fixar a ordem dos vetores da coleção e registrar os parâmetros exatos no resumo JSON. |
| Contaminação de consultas na coleção indexada | Utilizar exclusivamente imagens externas de `C:\swedish-leaf-queries` (verificando ausência no catálogo). |

---

## 4. Protocolo de Execução Reproduzível

1. Garantir que a coleção *Swedish Leaf* esteja carregada em `data/catalog.db` (via `experiments/pdi/prepare_collection.py`).
2. Executar o script automatizado de experimentos de Recuperação de Informação:
   ```powershell
   backend\.venv\Scripts\python.exe experiments\ir\run_ir_experiments.py --queries-dir C:\swedish-leaf-queries
   ```
3. Artefatos gerados automaticamente em `experiments/ir/results/`:
   - `resultados_qualidade_topk.csv`: métricas `P@K`, `R@K`, `F1@K`, `MAP@K`, `MRR` e `nDCG@K` por abordagem, métrica e `top_k`.
   - `resultados_indices_faiss.csv`: comparativo de qualidade, fidelidade ao exato, latência (`mean`, `p50`, `p95`), tempo de construção e tamanho em disco para `Flat`, `IVFFlat` e `HNSW`.
   - `resultados_por_classe.csv`: desempenho detalhado por espécie de folha (identificação de classes críticas).
   - `analise_erros_ir.json`: diagnóstico de falsos positivos, falsos negativos e pares de classes mais confundidos.
   - `resumo_ir.json`: consolidação completa com metadados do ambiente para citação no relatório técnico.
   - Gráficos PNG: `grafico_qualidade_topk.png`, `grafico_indices_tradeoff.png` e `grafico_desempenho_classes.png`.
