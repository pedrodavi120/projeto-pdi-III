# UNIVERSIDADE FEDERAL DO RIO GRANDE DO NORTE (UFRN)
# ESCOLA AGRÍCOLA DE JUNDIAÍ (EAJ)
# ANÁLISE E DESENVOLVIMENTO DE SISTEMAS

**Disciplina:** TAD0018 — Processamento Digital de Imagens (Turma 01)  
**Projeto da Unidade III:** Recuperação de Informação por Imagem  
**Papel:** Engenheiro de Processamento Digital de Imagens  
**Autor:** Thiago de Lima  
**Equipe:** Pedro Davi (Arquiteto de Software), Thiago de Lima (Engenheiro de PDI), Cleiton Mizael (Engenheiro de Recuperação de Informação)  
**Local e Ano:** Macaíba/RN, 2026  

---

## 1. INTRODUÇÃO

Sistemas de Recuperação de Informação por Imagem (*Content-Based Image Retrieval* — CBIR) permitem buscar imagens visualmente semelhantes em uma coleção a partir de uma imagem de consulta. Para que essa comparação seja possível, cada imagem precisa ser convertida em um vetor numérico capaz de representar suas características visuais de forma consistente tanto na etapa de indexação quanto na etapa de consulta.

No projeto da Unidade III da disciplina de Processamento Digital de Imagens, o sistema foi dividido em três papéis complementares: Arquitetura de Software, Engenharia de PDI e Engenharia de Recuperação de Informação. Este relatório trata especificamente das responsabilidades do Engenheiro de PDI, que envolvem a definição e implementação das técnicas de segmentação, representação, descrição e extração de características nas abordagens tradicional e profunda, bem como a validação experimental da qualidade dessas representações diante de variações visuais nos objetos de interesse.

---

## 2. REPRESENTAÇÃO E EXTRAÇÃO DE CARACTERÍSTICAS

Para garantir compatibilidade com a indexação vetorial no FAISS e consistência entre indexação e consulta, ambas as abordagens implementam a mesma interface de extração, retornando um vetor numérico unidimensional do tipo `float32`, com comprimento fixo e normalizado pela norma L2 (comprimento unitário).

### 2.1 Abordagem Tradicional de PDI

Na abordagem tradicional, aplicou-se a sequência clássica de PDI: pré-processamento, segmentação, representação e descrição. O problema escolhido utiliza imagens de folhas da base *Swedish Leaf*, em que cada fotografia apresenta uma folha principal sobre fundo claro.

O processo de segmentação segue quatro etapas sequenciais:
1. **Conversão para escala de cinza e suavização:** a imagem RGB é convertida para níveis de cinza e filtrada com um filtro Gaussiano (máscara 5×5) para reduzir ruídos pontuais antes da binarização.
2. **Limiarização automática de Otsu:** o algoritmo de Otsu calcula automaticamente o limiar entre a folha e o fundo. Em seguida, verifica-se a intensidade média das bordas da imagem para garantir que o objeto de interesse fique representado em branco (255) e o fundo em preto (0), invertendo a máscara quando o fundo claro resulta em pixels brancos nas bordas.
3. **Morfologia matemática:** aplicam-se as operações de abertura (erosão seguida de dilatação) para remover pequenos ruídos isolados no fundo e fechamento (dilatação seguida de erosão) para preencher pequenas falhas internas na região da folha, usando um elemento estruturante elíptico de tamanho 5×5.
4. **Seleção do maior contorno:** identificam-se os contornos externos da máscara binária, mantendo apenas a maior região conectada como máscara final da folha.

A partir da máscara e do contorno obtidos na segmentação, são extraídos **35 descritores numéricos**, organizados em três grupos:
- **Descritores de forma (9 valores):** os 7 Momentos Invariantes de Hu (em escala logarítmica para equilibrar ordens de grandeza), a circularidade ($4\pi \cdot \text{Área} / \text{Perímetro}^2$) e a razão de aspecto ($\text{Largura} / \text{Altura}$ do retângulo envolvente).
- **Descritores de cor (24 valores):** conversão da imagem para o espaço HSV e cálculo do histograma normalizado com 8 faixas por canal (Matiz, Saturação e Valor), utilizando a máscara binária para contabilizar apenas os pixels pertencentes à folha e ignorar o fundo.
- **Descritores de textura (2 valores):** média e desvio padrão normalizados dos níveis de cinza calculados sobre os pixels internos à máscara segmentada.

Por fim, os 35 valores são concatenados e normalizados pela norma L2.

### 2.2 Abordagem Profunda com DINOv2

Na abordagem profunda, utilizou-se o modelo pré-treinado DINOv2 na variante `dinov2_vits14`, sem realização de treinamento ou ajuste fino. Cada imagem de entrada passa pelo pré-processamento padrão exigido pelo modelo: conversão para RGB, redimensionamento para 256 pixels, recorte central de 224×224 pixels, conversão para tensor e normalização pelas médias e desvios padrão do conjunto ImageNet.

A inferência é executada em modo de avaliação (`eval`) e sem cálculo de gradientes (`no_grad`), gerando diretamente um vetor de características de **384 dimensões** em `float32`, também normalizado pela norma L2 para manter compatibilidade com a busca por similaridade.

---

## 3. DESENHO EXPERIMENTAL

### 3.1 Objetivo e Hipóteses

O experimento tem como objetivo avaliar a qualidade da segmentação tradicional e identificar os limites das transformações geométricas e alterações de aparência em que as representações tradicional e profunda continuam adequadas à recuperação das folhas.

Foram formuladas três hipóteses:
- **H1:** A segmentação por Otsu + morfologia isola adequadamente a folha em fundo uniforme, mas erros de segmentação causados por baixo contraste ou ruído forte degradam diretamente os descritores tradicionais.
- **H2:** Na abordagem tradicional, variações de escala moderada preservam bem a representação, enquanto rotações de 90°, espelhamento e cisalhamento reduzem a similaridade por afetarem a razão de aspecto do retângulo envolvente e o sinal do 7° Momento de Hu.
- **H3:** Alterações intensas de brilho e ruído afetam mais a abordagem tradicional (por deslocarem o limiar de Otsu e os valores HSV) do que o modelo DINOv2.

### 3.2 Base de Imagens e Variáveis do Experimento

Utilizou-se um subconjunto da base *Swedish Leaf* composto por 15 classes (`leaf1` a `leaf15`), com 30 imagens por classe na coleção indexada (450 imagens no total), padronizadas em JPEG com lado maior de até 512 pixels. Para as consultas, separaram-se 15 imagens externas (1 por classe) que nunca integraram a coleção indexada.

As variáveis do experimento foram definidas da seguinte forma:
- **Variáveis independentes:**
  - Abordagem de extração: Tradicional (35 dimensões) vs. DINOv2 (384 dimensões);
  - Transformações geométricas: Escala (`0.50x`, `0.75x`, `1.00x`, `1.25x`, `1.50x`), Translação (`0%`, `10%`, `20%`, `30%`), Rotação (`0°`, `15°`, `45°`, `90°`, `135°`, `180°`), Espelhamento (Horizontal e Vertical) e Cisalhamento (`0.0`, `0.1`, `0.2`, `0.3`, `0.4`);
  - Alterações de aparência: Brilho (`-60`, `-30`, `0`, `+30`, `+60`), Contraste (`0.50x`, `0.75x`, `1.00x`, `1.25x`, `1.50x`), Borramento Gaussiano (kernels `3×3`, `7×7`, `11×11`) e Ruído Gaussiano ($\sigma \in \{10, 25, 40\}$).
- **Variáveis dependentes:**
  - Similaridade do Cosseno média: produto escalar entre o vetor normalizado da imagem original e o da imagem transformada (de 0 a 1 para vetores alinhados);
  - Taxa de acerto Top-1 por classe (%): percentual de consultas transformadas cujo vizinho mais próximo na coleção de 450 imagens pertence à classe correta da folha.
- **Variáveis controladas:** mesmo conjunto fixo de 450 imagens na coleção, mesmas 15 imagens de consulta e mesma cor de preenchimento de bordas (estimada pela mediana das bordas originais) durante rotações, translações e cisalhamentos.

### 3.3 Fontes de Ruído, Métricas e Protocolo de Execução

Para evitar que transformações geométricas criassem bordas pretas artificiais (que distorceriam o limiar de Otsu e o histograma), as regiões vazias criadas por rotação, translação e cisalhamento foram preenchidas com a cor mediana do fundo original. Nos testes com ruído Gaussiano, utilizou-se semente aleatória fixa (`seed=42`) para garantir reprodutibilidade. O critério adotado para identificar o **limite útil** de uma transformação foi a observação do ponto em que a similaridade cosseno cai de forma acentuada ou a taxa de acerto Top-1 fica abaixo do patamar inicial da abordagem.

---

## 4. RESULTADOS E DISCUSSÕES

### 4.1 Avaliação Visual da Segmentação

![Exemplos de segmentação tradicional](../../experiments/pdi/results/segmentacao_exemplos.png)

A Figura 1 apresenta exemplos da etapa de segmentação tradicional aplicada a quatro classes distintas de folhas. Observa-se que a combinação de suavização Gaussiana, limiarização de Otsu e morfologia matemática conseguiu separar a folha do fundo e extrair o contorno principal de forma limpa, preservando bordas serrilhadas e recortes característicos.

Como critério de qualidade da segmentação, verificou-se que, quando o contraste entre folha e fundo é preservado, a máscara cobre exclusivamente o objeto de interesse, garantindo que o histograma HSV e as estatísticas em cinza não sejam contaminados pelo fundo. Por outro lado, em condições de ruído severo ou aumento excessivo de brilho, parte da folha passa a se confundir com o fundo durante a limiarização, alterando simultaneamente a forma do contorno e os descritores de cor e textura.

### 4.2 Influência das Transformações Geométricas

![Gráfico das transformações geométricas](../../experiments/pdi/results/grafico_geometricas.png)

![Tabela 1 - Transformações geométricas](../../experiments/pdi/results/tabela_geometricas.png)

Analisando os limites obtidos na Tabela 1:
- **Escala:** ambas as abordagens se mantiveram estáveis em toda a faixa testada (`0.50x` a `1.50x`), com pequena queda tradicional apenas em `1.50x` (Top-1 de 41,7%).
- **Translação:** o limite prático da abordagem tradicional ocorreu em **10%** (Top-1 de 41,7%). Em `20%` e `30%`, parte da folha foi cortada pelas bordas da imagem, derrubando o acerto para **25,0%**.
- **Rotação:** a abordagem tradicional manteve 50,0% de acerto em `15°` e `180°`, mas caiu fortemente em `45°` (33,3%) e `90°` (8,3%, similaridade 0,268). Isso confirma a hipótese H2: embora os Momentos de Hu sejam invariantes à rotação, o descritor de razão de aspecto (`largura/altura`) inverte seu valor quando a folha é girada em 90°.
- **Espelhamento:** a similaridade cosseno tradicional caiu para 0,240 (horizontal) e 0,295 (vertical) porque o 7º Momento de Hu muda de sinal sob reflexão.
- **Cisalhamento:** deformou a geometria da folha e reduziu a similaridade tradicional já no fator `0.1` (0,496), caindo para 0,318 em `0.4`.
- **DINOv2:** manteve similaridade acima de 0,85 e acerto Top-1 entre **91,7% e 100,0%** em todas as transformações geométricas testadas.

### 4.3 Influência das Alterações de Brilho, Contraste e Textura

![Gráfico das alterações de aparência](../../experiments/pdi/results/grafico_aparencia.png)

![Tabela 2 - Alterações de aparência](../../experiments/pdi/results/tabela_aparencia.png)

Confirmando a hipótese H3, a abordagem tradicional apresentou forte degradação no aumento de brilho (`+30` caiu para 16,7% e `+60` para **8,3%**) e na redução de contraste (`0.50x` e `0.75x` caíram para **16,7%**). Nesses cenários, a folha fica mais próxima do tom claro do fundo, prejudicando a separação de Otsu e alterando o histograma HSV. Nos testes de textura, a abordagem tradicional tolerou borramento até `7×7` e ruído até `Sigma 25` (50,0%–58,3%), tendo seu limite ultrapassado em `Sigma 40` (25,0%). O DINOv2 manteve **100,0%** de acerto Top-1 em todas as variações de aparência.

---

## 5. VANTAGENS, LIMITAÇÕES E SUGESTÕES DE MELHORIA

- **Abordagem Tradicional:**
  1. *Vantagens:* alta interpretabilidade (cada número do vetor representa forma, cor ou textura), execução rápida em CPU sem necessidade de modelos pesados e baixa dimensionalidade (35 valores).
  2. *Limitações:* dependência direta da qualidade da segmentação (sensível a alto brilho, baixo contraste e ruído intenso) e perda de invariância em rotações de 90° e espelhamento devido à razão de aspecto e ao 7º Momento de Hu.
- **Abordagem Profunda (DINOv2):**
  1. *Vantagens:* robustez superior diante de todas as transformações geométricas e de aparência testadas, atingindo até 100,0% de acerto Top-1 sem necessidade de segmentação prévia.
  2. *Limitações:* menor interpretabilidade (vetor de 384 dimensões aprendido automaticamente) e maior custo computacional em CPU quando comparada aos cálculos clássicos.
- **Sugestões de melhoria:**
  1. Substituir a razão de aspecto do retângulo alinhado aos eixos pela razão de aspecto do retângulo rotacionado de área mínima (`minAreaRect`), tornando o descritor tradicional invariante à rotação de 90°.
  2. Aplicar equalização de histograma ou normalização de iluminação antes da limiarização de Otsu para reduzir a sensibilidade a variações de brilho e contraste.
  3. Utilizar apenas os 6 primeiros Momentos de Hu (ou o módulo do 7º momento) para preservar a invariância ao espelhamento.

---

## 6. CONCLUSÃO

Os módulos de extração tradicional e profunda foram integrados com sucesso à arquitetura cliente-servidor do sistema, atendendo aos requisitos funcionais e não funcionais atribuídos ao Engenheiro de PDI. Os experimentos permitiram observar, de forma quantitativa e reproduzível, como a segmentação por Otsu e morfologia alimenta os descritores clássicos e quais são os limites práticos de cada transformação. Enquanto a abordagem tradicional se destacou pela leveza e transparência conceitual — mantendo bom desempenho em escala e variações moderadas de textura —, a abordagem profunda com DINOv2 demonstrou superioridade consistente na preservação da similaridade e da classe das folhas diante de distorções geométricas e de iluminação.

---

## REFERÊNCIAS

ASSOCIAÇÃO BRASILEIRA DE NORMAS TÉCNICAS. **ABNT NBR 10719**: Informação e documentação — Relatório técnico e/ou científico — Apresentação. Rio de Janeiro: ABNT, 2015.

GONZALEZ, R. C.; WOODS, R. E. **Processamento Digital de Imagens**. 3. ed. São Paulo: Pearson Prentice Hall, 2010.

OQUAB, M. et al. **DINOv2: Learning Robust Visual Features without Supervision**. Transactions on Machine Learning Research, 2024. Disponível em: https://github.com/facebookresearch/dinov2. Acesso em: 08 dez. 2026.

SÖDERKVIST, O. **Computer Vision Classification of Leaves from Swedish Trees**. Linköping University, 2001. Disponível em: https://www.cvl.isy.liu.se/en/research/datasets/swedish-leaf/. Acesso em: 08 dez. 2026.
