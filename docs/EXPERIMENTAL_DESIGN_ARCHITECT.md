# Desenho Experimental — Arquiteto de Software (Pedro Davi)

**Objetivo Geral (Seção 3.1 do Projeto):** avaliar o **desempenho computacional** e a **escalabilidade** da arquitetura cliente-servidor em função do volume de imagens indexadas, identificando gargalos de processamento, comunicação e uso de memória, bem como os limites operacionais do sistema nos recursos computacionais disponíveis.

---

## 1. Formulação das Hipóteses

- **H1 (Gargalo de Extração na Abordagem Profunda):** O tempo total de resposta da consulta ($T_{total}$) será dominado pela etapa de extração de características ($T_{extract}$), especialmente na abordagem DINOv2 em CPU, mantendo a etapa de busca vetorial ($T_{search}$) sub-linear ou de baixa ordem de grandeza em coleções até milhares de imagens.
- **H2 (Crescimento da Indexação):** O tempo total de indexação em lote ($T_{index\_lote}$) crescerá linearmente ($O(N)$) com o número de imagens $N$ da coleção, enquanto o consumo de memória RAM do processo crescerá de forma proporcional à matriz de descritores e ao modelo carregado.
- **H3 (Impacto de `top_k`):** A variação de `top_k` $\in \{5, 10, 20\}$ exercerá impacto residual sobre a latência total quando comparada ao custo de decodificação HTTP/imagem e extração de características.

---

## 2. Variáveis do Experimento

### 2.1 Variáveis Independentes (Manipuladas)
1. **Volume da coleção ($N$):** número de imagens indexadas — níveis planejados: $N \in \{50, 200, 500, 1000\}$ (ajustável conforme tamanho final da base da equipe).
2. **Abordagem de extração:** `traditional` (PDI) vs. `deep` (DINOv2).
3. **Quantidade de resultados solicitados (`top_k`):** $\{5, 10, 20\}$.
4. **Concorrência de clientes:** requisições sequenciais ($C = 1$) vs. requisições concorrentes ($C \in \{1, 4\}$).

### 2.2 Variáveis Dependentes (Medidas)
1. **Latência total ponta a ponta no cliente ($T_{e2e}$, ms):** tempo desde o envio da requisição HTTP `POST /api/v1/search` até o recebimento completo da resposta JSON.
2. **Latência por estágio no servidor (ms):**
   - $T_{decode}$: validação e decodificação da imagem de consulta;
   - $T_{extract}$: tempo de extração do vetor de características;
   - $T_{search}$: tempo de consulta no índice FAISS + resolução no SQLite.
   - *Overhead de rede/serialização:* $T_{overhead} = T_{e2e} - T_{total\_servidor}$.
3. **Vazão (*Throughput*, QPS):** consultas concluídas com sucesso por segundo.
4. **Tempo de indexação em lote ($T_{index\_lote}$, ms):** tempo para indexar $N$ imagens via `POST /api/v1/collection/index`.
5. **Consumo de recursos:** memória residente do processo servidor (RSS em MB, via `psutil` em `/api/v1/system/status`) e tamanho do arquivo de índice em disco (KB/MB).

### 2.3 Variáveis Controladas
- Mesmo hardware de execução (CPU, RAM e armazenamento local documentados em `/api/v1/system/status`).
- Mesma resolução padrão ou conjunto fixo de imagens de consulta externas (10 imagens fixas).
- Servidor executado em modo local sem reload (`uvicorn app.main:app --host 127.0.0.1 --port 8000`).
- Mesmo conjunto de imagens em cada nível de $N$ para ambas as abordagens.

### 2.4 Fontes de Ruído e Mitigação
| Fonte de Ruído | Estratégia de Mitigação |
| :--- | :--- |
| *Cold start* (carregamento inicial de pesos do DINOv2 / cache de disco) | Executar 3 consultas de aquecimento (*warm-up*) descartadas antes das medições formais. |
| Processos em segundo plano no SO / *thermal throttling* | Executar repetições ($R = 20$ consultas por configuração) e reportar média, desvio padrão e percentis (p50, p95, p99). |
| Variação de tamanho de arquivo das consultas | Usar conjunto fixo e estratificado de imagens de consulta, registrando tamanho em bytes e resolução. |

---

## 3. Métricas Quantitativas e Justificativa

- **Mediana (p50) e Percentis p95 / p99:** preferidos em sistemas cliente-servidor em relação à média isolada porque capturam caudas de latência causadas por *garbage collection* ou contenção de I/O.
- **Média e Desvio Padrão:** avaliam estabilidade e dispersão entre execuções repetidas.
- **Decomposição Percentual por Estágio ($T_{decode}, T_{extract}, T_{search}, T_{overhead}$):** identifica objetivamente onde está o gargalo arquitetural (rede, PDI/inferência ou FAISS).
- **Throughput (QPS):** quantifica a capacidade de atendimento simultâneo do servidor sob carga.

---

## 4. Protocolo de Execução Reproduzível

1. Subir o servidor sem `--reload`:
   ```powershell
   cd backend
   .\.venv\Scripts\uvicorn app.main:app --host 127.0.0.1 --port 8000
   ```
2. Povoar a coleção com $N$ imagens e indexar ambas as abordagens.
3. Executar o script automatizado do arquiteto:
   ```powershell
   python experiments/architect/benchmark_scalability.py --base-url http://127.0.0.1:8000 --query-dir <caminho_queries> --approach traditional --top-k 5 10 20 --repeats 20
   ```
4. Repetir para `--approach deep` e para cada volume $N$ definido no protocolo.
5. Os resultados brutos (CSV e resumo estatístico JSON) são salvos automaticamente em `experiments/architect/results/` com registro completo do ambiente computacional obtido de `/api/v1/system/status`.
