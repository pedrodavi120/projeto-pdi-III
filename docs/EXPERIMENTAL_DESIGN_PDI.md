# Desenho Experimental — Engenheiro de PDI (Thiago de Lima)

**Objetivo Geral (Seção 3.2 do Projeto):** avaliar a qualidade das representações visuais produzidas pelas abordagens **Tradicional** (segmentação por Otsu + morfologia e descritores de forma, cor e textura) e **Profunda** (DINOv2 pré-treinado) na tarefa de **identificação de imagens**, investigando a qualidade da segmentação e os limites das transformações geométricas e alterações de aparência em que as características preservam a similaridade e identificam corretamente o objeto específico na coleção.

---

## 1. Formulação das Hipóteses

- **H1 (Efeito da Segmentação):** Na abordagem tradicional, a qualidade da máscara binária (separação correta entre folha e fundo) impacta diretamente os descritores de forma, cor e textura; quando a segmentação isola bem a folha, o fundo é ignorado.
- **H2 (Transformações Geométricas):** Na tarefa de identificação exata da imagem, variações moderadas de escala preservam bem a representação, enquanto rotações de 90°, espelhamento, translações grandes e cisalhamento reduzem a similaridade tradicional e a taxa de identificação por afetarem a razão de aspecto do retângulo envolvente, o sinal do 7º Momento de Hu ou o recorte nas bordas.
- **H3 (Alterações de Brilho, Contraste e Textura):** Alterações fortes de brilho/contraste e ruído intenso degradam principalmente a abordagem tradicional (por afetarem o limiar de Otsu e o histograma HSV), enquanto o DINOv2 tende a manter maior robustez na identificação da imagem específica.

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
2. **Taxa de Identificação Top-1 e Top-5 (%):** percentual de consultas transformadas em que a **imagem exata correspondente (`image_id` idêntico)** é recuperada em 1º lugar (Top-1) ou entre os 5 primeiros resultados (Top-5) na coleção indexada de 450 imagens — usada para definir objetivamente o **limite útil** de cada transformação na identificação do objeto.

### 2.3 Variáveis Controladas
- Mesma coleção indexada de **450 imagens únicas** (em `data/images/` e `data/catalog.db`).
- Mesmo conjunto fixo de **15 imagens de referência** distribuídas ao longo da coleção, submetidas às mesmas transformações.
- Mesma cor de preenchimento nas bordas durante rotações/translações/cisalhamentos (estimada pela mediana das bordas da imagem original, evitando bordas pretas artificiais).

### 2.4 Fontes de Ruído e Mitigação
| Fonte de Ruído | Estratégia de Mitigação |
| :--- | :--- |
| Bordas pretas artificiais criadas ao girar ou transladar | Preenchimento das bordas com a cor média/mediana do fundo original da imagem. |
| Semente aleatória na geração de ruído Gaussiano | Uso de semente fixa (`seed=42`) no gerador NumPy para garantir reprodutibilidade. |
| Viés de escolher apenas um tipo de folha | Seleção distribuída de 15 imagens distintas ao longo de toda a coleção. |

---

## 3. Protocolo de Execução Reproduzível

```powershell
python experiments/pdi/run_pdi_experiments.py
python experiments/pdi/render_tables.py
```

Os resultados (CSV, JSON e gráficos/tabelas PNG) são salvos automaticamente em `experiments/pdi/results/`.
