# Desenho Experimental — Engenheiro de PDI (Thiago de Lima)

**Objetivo Geral (Seção 3.2 do Projeto):** avaliar a qualidade das representações visuais produzidas pelas abordagens **Tradicional** (segmentação por Otsu + morfologia e descritores de forma, cor e textura) e **Profunda** (DINOv2 pré-treinado) sobre a base de folhas (*Swedish Leaf*), investigando a qualidade da segmentação e os limites das transformações geométricas e alterações de aparência em que as características preservam a similaridade e a classe do objeto.

---

## 1. Formulação das Hipóteses

- **H1 (Efeito da Segmentação):** Na abordagem tradicional, a qualidade da máscara binária (separação correta entre folha e fundo) impacta diretamente os descritores de forma, cor e textura; quando a segmentação isola bem a folha, o fundo é ignorado.
- **H2 (Transformações Geométricas):** Os Momentos de Hu preservam bem rotação, translação, escala moderada e espelhamento, mas descritores como a razão de aspecto do retângulo envolvente e o cisalhamento degradam a similaridade tradicional mais rápido do que no DINOv2.
- **H3 (Alterações de Brilho, Contraste e Textura):** Alterações fortes de brilho/contraste e borramento reduzem a similaridade principalmente na abordagem tradicional (por afetarem o histograma HSV, os níveis de cinza e o limiar de Otsu), enquanto o DINOv2 tende a manter maior robustez semântica até níveis moderados.

---

## 2. Variáveis do Experimento

### 2.1 Variáveis Independentes (Manipuladas)
1. **Abordagem de extração:** `traditional` (35 dimensões) vs. `deep` (DINOv2 `dinov2_vits14`, 384 dimensões).
2. **Transformações geométricas:**
   - **Escala:** fatores $\{0.50, 0.75, 1.00, 1.25, 1.50\}$
   - **Translação:** deslocamento de $\{0\%, 10\%, 20\%, 30\%\}$ nas dimensões da imagem
   - **Rotação:** ângulos $\{0^\circ, 15^\circ, 45^\circ, 90^\circ, 135^\circ, 180^\circ\}$
   - **Espelhamento:** horizontal e vertical
   - **Cisalhamento (*shear*):** fatores $\{0.0, 0.1, 0.2, 0.3, 0.4\}$
3. **Alterações de aparência:**
   - **Brilho:** deslocamento de intensidade $\{-60, -30, 0, +30, +60\}$
   - **Contraste:** fator multiplicativo $\{0.50, 0.75, 1.00, 1.25, 1.50\}$
   - **Textura (borramento e ruído):** filtro Gaussiano com *kernel* $\{3, 7, 11\}$ e ruído Gaussiano com $\sigma \in \{10, 25, 40\}$

### 2.2 Variáveis Dependentes (Medidas)
1. **Similaridade do Cosseno (Original vs. Transformada):** produto escalar entre o vetor normalizado da imagem original e o da imagem transformada (varia de $-1$ a $1$; quanto mais próximo de $1$, maior a preservação da representação).
2. **Taxa de Acerto Top-1 por Classe (%):** percentual de consultas transformadas cujo vizinho mais próximo na coleção indexada (450 imagens) pertence à mesma classe da folha original — usada para definir objetivamente o **limite útil** de cada transformação.

### 2.3 Variáveis Controladas
- Mesma coleção indexada de **450 imagens** (15 classes, 30 imagens por classe em `data/images/`).
- Mesmo conjunto de **15 imagens externas** (1 por classe, de `C:\swedish-leaf-queries`), nunca presentes na coleção.
- Mesma cor de preenchimento nas bordas durante rotações/translações/cisalhamentos (estimada pela mediana das bordas da imagem original, evitando bordas pretas artificiais).

### 2.4 Fontes de Ruído e Mitigação
| Fonte de Ruído | Estratégia de Mitigação |
| :--- | :--- |
| Bordas pretas artificiais criadas ao girar ou transladar | Preenchimento das bordas com a cor média/mediana do fundo original da imagem. |
| Semente aleatória na geração de ruído Gaussiano | Uso de semente fixa (`seed=42`) no gerador NumPy para garantir reprodutibilidade. |
| Viés de escolher apenas uma classe fácil | Avaliação distribuída em todas as 15 classes de folhas da coleção. |

---

## 3. Protocolo de Execução Reproduzível

```powershell
python experiments/pdi/run_pdi_experiments.py
```

Os resultados (CSV, JSON e gráficos PNG) são salvos automaticamente em `experiments/pdi/results/`.
