# Desenho Experimental — Engenheiro de Recuperação de Informação (Cleiton Mizael)

**Objetivo Geral (Seção 3.3 do Projeto):** avaliar a **qualidade da recuperação na tarefa de identificação de imagens (instâncias)** e o **desempenho computacional das consultas** no índice vetorial FAISS para as abordagens **Tradicional** (descritores de PDI — 35 dimensões) e **Profunda** (DINOv2 — 384 dimensões), investigando o critério de relevância, a influência das medidas de similaridade e dos parâmetros de indexação/busca sobre a eficácia e a velocidade, bem como os casos de falsos positivos e falsos negativos.

---

## 1. Formulação das Hipóteses

- **H1 (Eficácia entre Representações na Identificação):** A indexação dos embeddings profundos do DINOv2 (384D) alcançará valores superiores de **`Recall@K`** e **`MRR`** em comparação aos descritores tradicionais de PDI (35D) em consultas com variações geométricas e fotométricas moderadas, enquanto a abordagem tradicional poderá se aproximar ou superar o DINOv2 apenas sob ruído/borramento moderado devido à suavização da segmentação.
- **H2 (Equivalência Monotônica entre Cosseno e L2 em Vetores Unitários):** Como ambas as abordagens produzem vetores normalizados pela norma L2 ($\|u\|_2 = \|v\|_2 = 1$), a ordenação obtida por similaridade do cosseno (`IndexFlatIP`) e por distância Euclidiana (`IndexFlatL2`) será matematicamente equivalente ($\|u - v\|_2^2 = 2 - 2\langle u, v \rangle$), produzindo os mesmos valores de `Recall@K` e `MRR`.
- **H3 (Trade-off Qualidade × Velocidade em Índices FAISS):** Em índices aproximados (`IndexIVFFlat` e `IndexHNSWFlat`), parâmetros restritivos (`nprobe` ou `efSearch` baixos) reduzirão a fidelidade em relação à busca exata (`IndexFlatIP`), gerando falsos negativos (perda da instância-alvo no Top-K) e queda no `MRR`; para coleções de centenas de imagens ($N = 450$), a busca exata (`IndexFlatIP`) garante 100% de fidelidade com latência sub-milissegundo.
- **H4 (Perfil de Erros de Recuperação):** Falsos positivos (outras imagens da coleção ranqueadas acima da instância verdadeira) ocorrerão na abordagem tradicional principalmente sob variação de iluminação/contraste ou rotação/espelhamento, enquanto no DINOv2 ocorrerão em cenários com ruído fino ou forte perda de detalhes locais, além de falhas adicionais introduzidas por partições/grafos aproximados com baixa exploração (`nprobe=1`, `efSearch=4`).

---

## 2. Critério de Relevância e Base de Imagens

- **Base adotada (alinhada ao Engenheiro de PDI):** coleção indexada com **450 imagens únicas** da base *Swedish Leaf* em `data/images/` e `data/catalog.db` (padronizadas em JPEG com lado maior de até 512 pixels).
- **Conjunto de consultas externas de identificação:** selecionam-se **30 imagens de referência** distribuídas uniformemente ao longo das 450 imagens da coleção. Para cada referência, geram-se consultas externas em memória (nunca inseridas no catálogo, atendendo a `RF08`) simulando **6 cenários realistas de variação de captura**:
  1. **Recompressão JPEG (`jpeg_q75`):** mesma instância recompactada com qualidade 75;
  2. **Escala moderada (`escala_0.80x`):** redução proporcional para 80%;
  3. **Rotação moderada (`rotacao_20deg`):** rotação de 20° com preenchimento pela cor mediana das bordas;
  4. **Iluminação/Contraste (`brilho_+25_contraste_0.85`):** variação fotométrica combinada;
  5. **Ruído e borramento (`gauss3_ruido15`):** filtro Gaussiano 3×3 + ruído Gaussiano ($\sigma = 15$, semente fixa `seed=42`);
  6. **Cenário combinado realista (`combinado`):** rotação de 12° + escala 0.90x + brilho +15 + ruído leve ($\sigma = 8$).
  - Total: **180 consultas externas de identificação** ($30 \times 6$), todas com alvo exato conhecido (`target_image_id`).
- **Critério formal de relevância (Identificação de Instância):** dada uma consulta $q$ derivada da imagem-alvo $d^*$ (`target_image_id`) e uma imagem recuperada $d_i$ na posição $i$ do ranking:
  $$\text{rel}(q, d_i) = \begin{cases} 1, & \text{se } \text{id}(d_i) = \text{id}(d^*) \\ 0, & \text{caso contrário} \end{cases}$$
- **Justificativa:** na tarefa de **identificação de imagens**, o objetivo da aplicação é localizar exatamente a imagem correspondente ao objeto consultado dentro da coleção de 450 registros únicos, havendo exatamente **1 documento relevante** por consulta ($R_q = 1$).

---

## 3. Escolha e Justificativa das Duas Métricas de Qualidade

Para avaliar de forma objetiva e não redundante a tarefa de identificação de instância, adotam-se **exatamente duas métricas principais de Recuperação de Informação**:

1. **`Recall@K` (equivalente a `Hit@K` / Taxa de Identificação Top-K) para $K \in \{1, 5, 10, 20\}$:**
   $$\text{Recall@K} = \frac{1}{|Q|} \sum_{q \in Q} \mathbb{I}\!\left[\text{rank}(q, d^*) \le K\right]$$
   Mede a fração de consultas em que a imagem exata (`target_image_id`) aparece entre os $K$ primeiros resultados retornados pelo FAISS (escala intuitiva de $0\%$ a $100\%$).
2. **`MRR` (*Mean Reciprocal Rank*):**
   $$\text{MRR} = \frac{1}{|Q|} \sum_{q \in Q} \frac{1}{\text{rank}(q, d^*)}$$
   (atribuindo $0$ quando a instância-alvo não aparece no corte máximo avaliado $K_{\max} = 20$). Mede **quão no topo** do ranking a imagem exata é posicionada: acertos em 1º lugar valem $1{,}00$, em 2º lugar valem $0{,}50$, em 5º lugar valem $0{,}20$, penalizando quedas de posição que o `Recall@K` isolado não distingue.

> **Justificativa técnica (`Recall@K` vs. `Precision@K` na identificação de instância):**  
> Como existe **apenas 1 imagem relevante na coleção** para cada consulta ($R_q = 1$), a métrica `Precision@K` fica matematicamente limitada ao teto máximo de $1/K$ (ex.: mesmo um sistema 100% perfeito obteria no máximo `Precision@5 = 0,20` e `Precision@10 = 0,10`), pois $\text{Precision@K} = \text{Recall@K} / K$. Em $K = 1$, `Recall@1` coincide exatamente com `Precision@1`. Assim, o par **`Recall@K` + `MRR`** é a escolha matematicamente mais adequada, interpretável e alinhada aos resultados Top-1/Top-5 do Engenheiro de PDI.

---

## 4. Variáveis do Experimento

### 4.1 Variáveis Independentes (Manipuladas)
1. **Abordagem de representação:** `traditional` (35D, L2-normalizado) vs. `deep` (DINOv2 `dinov2_vits14`, 384D, L2-normalizado).
2. **Métrica de similaridade/distância no FAISS:**
   - Similaridade do Cosseno (`metric="cosine"`, `METRIC_INNER_PRODUCT` sobre vetores L2-normalizados);
   - Distância Euclidiana L2 (`metric="l2"`, `METRIC_L2`).
3. **Estrutura de índice e parâmetros de busca no FAISS:**
   - Busca exata: `flat` (`IndexFlatIP` / `IndexFlatL2`);
   - Índice invertido aproximado: `ivf_flat` (`nlist=16`, variando `nprobe` $\in \{1, 2, 4, 8, 16\}$);
   - Grafo hierárquico aproximado: `hnsw` (`M=16`, `efConstruction=40`, variando `efSearch` $\in \{4, 8, 16, 32, 64\}$).
4. **Quantidade de resultados retornados (`top_k`):** $K \in \{1, 5, 10, 20\}$.
5. **Cenário de variação da consulta externa:** os 6 cenários definidos na Seção 2.

### 4.2 Variáveis Dependentes (Medidas)
1. **Qualidade da recuperação (2 métricas principais):**
   - **`Recall@K`** ($K \in \{1, 5, 10, 20\}$);
   - **`MRR`** (*Mean Reciprocal Rank*, corte até $K = 20$).
2. **Desempenho computacional do índice FAISS:**
   - **Latência de busca vetorial ($T_{search}$):** média, mediana (p50) e percentil p95 em milissegundos (ms);
   - **Tempo de construção/treinamento do índice ($T_{build}$, ms);**
   - **Tamanho do índice persistido em disco (KB),** somando `.faiss` + `.meta.json`;
   - **Fidelidade estrutural ao índice exato** (apenas para comparar `IVFFlat`/`HNSW` frente ao `Flat`: percentual de preservação do Top-10 exato do FAISS).
3. **Diagnóstico de erros:**
   - Taxa de falhas por cenário de consulta;
   - Casos detalhados de **falsos negativos** (instância-alvo ausente do Top-5 / Top-10) e **falsos positivos** (imagens incorretas que superaram o *score* da imagem verdadeira no topo do ranking).

### 4.3 Variáveis Controladas
- Mesma coleção indexada (`data/catalog.db` + `data/images/`, 450 imagens únicas) e mesmo conjunto fixo de 180 consultas externas para todas as configurações.
- Mesmos vetores pré-extraídos pelas implementações reais `TraditionalFeatureExtractor` e `DinoV2FeatureExtractor` (garantindo RN07).
- Mesma semente aleatória (`seed=42`) na geração das consultas com ruído e mesma cor mediana de borda nas transformações geométricas.
- Mesmo hardware, processo Python e versão do `faiss-cpu`.

### 4.4 Fontes de Ruído e Mitigação
| Fonte de Ruído | Estratégia de Mitigação |
| :--- | :--- |
| *Warm-up* de cache de CPU e estruturas internas do FAISS | Executar 5 baterias iniciais de aquecimento descartadas antes da cronometragem formal. |
| Flutuações do escalonador do SO em tempos sub-milissegundo | Repetir a bateria de busca ($R = 30$ passagens por configuração) com `time.perf_counter()` e reportar média, p50 e p95. |
| Bordas pretas artificiais em rotações | Preenchimento das bordas com a cor mediana das bordas originais da imagem. |
| Aleatoriedade no ruído das consultas e k-means do `IVFFlat` | Fixar `seed=42` no gerador NumPy e manter a ordem fixa dos vetores na indexação. |

---

## 5. Protocolo de Execução Reproduzível

1. Garantir que a coleção de 450 imagens esteja carregada em `data/catalog.db` (via `experiments/pdi/prepare_collection.py`).
2. Executar o script automatizado de experimentos de Recuperação de Informação:
   ```powershell
   backend\.venv\Scripts\python.exe experiments\ir\run_ir_experiments.py
   ```
3. Artefatos gerados automaticamente em `experiments/ir/results/`:
   - `resultados_qualidade_topk.csv`: `Recall@K` (`K ∈ {1, 5, 10, 20}`) e `MRR` por abordagem e métrica (`cosine` vs. `l2`).
   - `resultados_por_cenario.csv`: `Recall@1`, `Recall@5`, `Recall@10` e `MRR` discriminados por cenário de consulta externa.
   - `resultados_indices_faiss.csv`: comparativo de `Recall@1`, `Recall@5`, `Recall@10`, `MRR`, fidelidade ao exato, latência (`mean`, `p50`, `p95`), tempo de construção e tamanho em disco para `Flat`, `IVFFlat` e `HNSW`.
   - `analise_erros_ir.json`: diagnóstico de falsos positivos (imagens incorretas no Top-1/Top-5 com *score* superior ao alvo) e falsos negativos (alvos perdidos fora do Top-5/Top-10).
   - `resumo_ir.json`: consolidação completa com metadados do ambiente para citação no relatório técnico.
   - Gráficos PNG: `grafico_qualidade_identificacao.png`, `grafico_indices_tradeoff.png` e `grafico_desempenho_cenarios.png`.
