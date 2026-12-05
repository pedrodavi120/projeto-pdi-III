import { AlertCircle, RefreshCw } from "lucide-react";
import type { SystemStatusResponse } from "../types/api";

interface SystemStatusViewProps {
  status: SystemStatusResponse | null;
  error: string | null;
  isLoading: boolean;
  onRefresh: () => void;
}

export function SystemStatusView({
  status,
  error,
  isLoading,
  onRefresh,
}: SystemStatusViewProps) {
  return (
    <div className="view-stack">
      <div className="view-intro">
        <div>
          <h2>Estado do sistema</h2>
          <p>Disponibilidade real dos módulos de Arquitetura, PDI e Recuperação Vetorial.</p>
        </div>
        <button type="button" className="btn btn-secondary" onClick={onRefresh} disabled={isLoading}>
          <RefreshCw size={16} strokeWidth={1.75} />
          {isLoading ? "Atualizando..." : "Atualizar"}
        </button>
      </div>

      {error && (
        <div className="notice notice-error" role="alert">
          <AlertCircle size={20} strokeWidth={1.75} />
          <div>
            <strong>Servidor inacessível</strong>
            <p>{error}</p>
          </div>
        </div>
      )}

      {!status && !error && (
        <section className="surface-card">
          <div className="empty-state">
            <p>Consultando estado do servidor...</p>
          </div>
        </section>
      )}

      {status && (
        <>
          <div className="kpi-grid">
            <div className="kpi-card">
              <span>Coleção armazenada</span>
              <strong>{status.collection.total_images}</strong>
            </div>
            <div className="kpi-card">
              <span>Indexadas (Tradicional)</span>
              <strong>{status.collection.indexed_traditional}</strong>
            </div>
            <div className="kpi-card">
              <span>Indexadas (DINOv2)</span>
              <strong>{status.collection.indexed_deep}</strong>
            </div>
          </div>

          <section className="surface-card">
            <div className="card-top">
              <div>
                <h3>Componentes da arquitetura</h3>
                <p className="card-subtitle">Status reportado diretamente pelo backend FastAPI.</p>
              </div>
            </div>

            <div className="settings-list">
              {status.components.map((comp) => {
                const isReady = comp.status === "ready";
                return (
                  <article key={comp.key} className="settings-row">
                    <div className="settings-main">
                      <strong>{comp.name}</strong>
                      <span>{comp.owner}</span>
                      {comp.details && <span>{comp.details}</span>}
                    </div>
                    <div className="settings-meta">
                      {comp.dimension !== null && (
                        <span className="status-pill pill-neutral">{comp.dimension}D</span>
                      )}
                      {comp.indexed_vectors !== null && (
                        <span className="status-pill pill-neutral">
                          {comp.indexed_vectors} vetores
                        </span>
                      )}
                      <span className={`status-pill ${isReady ? "pill-ok" : "pill-warn"}`}>
                        <span
                          className={`status-dot ${isReady ? "dot-ok" : "dot-warn"}`}
                          aria-hidden="true"
                        />
                        {isReady ? "Operacional" : "Pendente"}
                      </span>
                    </div>
                  </article>
                );
              })}
            </div>
          </section>

          <section className="surface-card">
            <div className="card-top">
              <div>
                <h3>Ambiente computacional</h3>
                <p className="card-subtitle">Recursos de hardware disponíveis no processo servidor.</p>
              </div>
            </div>

            <dl className="env-grid">
              <div>
                <dt>Python</dt>
                <dd>{status.environment.python_version}</dd>
              </div>
              <div>
                <dt>Plataforma</dt>
                <dd>{status.environment.platform}</dd>
              </div>
              <div>
                <dt>Núcleos de CPU</dt>
                <dd>{status.environment.cpu_count}</dd>
              </div>
              <div>
                <dt>Memória RAM total</dt>
                <dd>{status.environment.memory_total_mb.toFixed(0)} MB</dd>
              </div>
              <div>
                <dt>Memória do processo (RSS)</dt>
                <dd>{status.environment.process_rss_mb.toFixed(1)} MB</dd>
              </div>
            </dl>
          </section>
        </>
      )}
    </div>
  );
}
