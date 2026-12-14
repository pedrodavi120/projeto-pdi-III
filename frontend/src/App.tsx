import { useCallback, useEffect, useState } from "react";
import { Activity, Database, Search } from "lucide-react";
import { fetchSystemStatus } from "./api/client";
import { CollectionView } from "./components/CollectionView";
import { SearchView } from "./components/SearchView";
import { SystemStatusView } from "./components/SystemStatusView";
import type { SystemStatusResponse } from "./types/api";

type ActiveTab = "search" | "collection" | "status";

export function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>("search");
  const [systemStatus, setSystemStatus] = useState<SystemStatusResponse | null>(null);
  const [statusError, setStatusError] = useState<string | null>(null);
  const [isLoadingStatus, setIsLoadingStatus] = useState(true);

  const loadStatus = useCallback(async (retries = 0) => {
    setIsLoadingStatus(true);
    for (let attempt = 0; attempt <= retries; attempt++) {
      try {
        const data = await fetchSystemStatus();
        setSystemStatus(data);
        setStatusError(null);
        setIsLoadingStatus(false);
        return;
      } catch (err) {
        if (attempt < retries) {
          await new Promise((resolve) => setTimeout(resolve, 1500));
          continue;
        }
        setSystemStatus(null);
        setStatusError(err instanceof Error ? err.message : "Servidor indisponível.");
      }
    }
    setIsLoadingStatus(false);
  }, []);

  useEffect(() => {
    void loadStatus(4);
  }, [loadStatus]);

  return (
    <div className="app-shell">
      <a href="#conteudo-principal" className="skip-link">
        Pular para o conteúdo
      </a>

      <header className="app-header">
        <div className="header-bar">
          <div className="brand">
            <img src="/logo-ufrn.png" alt="UFRN" className="brand-logo" />
            <div className="brand-text">
              <h1>Busca Visual</h1>
              <p>TAD0018 • EAJ/UFRN</p>
            </div>
          </div>

          <nav className="segmented-nav" aria-label="Navegação principal">
            <button
              type="button"
              className={`segment-btn ${activeTab === "search" ? "active" : ""}`}
              onClick={() => setActiveTab("search")}
            >
              <Search size={16} strokeWidth={1.75} />
              Consulta
            </button>
            <button
              type="button"
              className={`segment-btn ${activeTab === "collection" ? "active" : ""}`}
              onClick={() => setActiveTab("collection")}
            >
              <Database size={16} strokeWidth={1.75} />
              Coleção
            </button>
            <button
              type="button"
              className={`segment-btn ${activeTab === "status" ? "active" : ""}`}
              onClick={() => setActiveTab("status")}
            >
              <Activity size={16} strokeWidth={1.75} />
              Sistema
            </button>
          </nav>

          <div className="connection-status" aria-live="polite">
            <span
              className={`status-dot ${
                statusError ? "dot-err" : systemStatus ? "dot-ok" : "dot-idle"
              }`}
              aria-hidden="true"
            />
            {statusError ? (
              <span>Offline</span>
            ) : systemStatus ? (
              <span>{systemStatus.collection.total_images} imagens</span>
            ) : (
              <span>Conectando</span>
            )}
          </div>
        </div>
      </header>

      <main id="conteudo-principal" className="main-content">
        {activeTab === "search" && <SearchView systemStatus={systemStatus} />}
        {activeTab === "collection" && (
          <CollectionView onCollectionChanged={() => void loadStatus()} />
        )}
        {activeTab === "status" && (
          <SystemStatusView
            status={systemStatus}
            error={statusError}
            isLoading={isLoadingStatus}
            onRefresh={() => void loadStatus()}
          />
        )}
      </main>
    </div>
  );
}

export default App;
