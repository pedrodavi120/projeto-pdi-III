import { useEffect, useState } from "react";
import { AlertCircle, Image as ImageIcon, Layers, Search, Sparkles, Upload } from "lucide-react";
import { ApiClientError, resolveImageUrl, searchSimilarImages } from "../api/client";
import type { ApproachType, SearchResponse, SystemStatusResponse } from "../types/api";

interface SearchViewProps {
  systemStatus: SystemStatusResponse | null;
}

export function SearchView({ systemStatus }: SearchViewProps) {
  const [queryFile, setQueryFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [approach, setApproach] = useState<ApproachType>("traditional");
  const [topK, setTopK] = useState<number>(5);
  const [isSearching, setIsSearching] = useState(false);
  const [errorBanner, setErrorBanner] = useState<{
    title: string;
    message: string;
    isNotImplemented: boolean;
  } | null>(null);
  const [searchResult, setSearchResult] = useState<SearchResponse | null>(null);

  useEffect(() => {
    if (!queryFile) {
      setPreviewUrl(null);
      return;
    }
    const objectUrl = URL.createObjectURL(queryFile);
    setPreviewUrl(objectUrl);
    return () => URL.revokeObjectURL(objectUrl);
  }, [queryFile]);

  const handleFileChange = (files: FileList | null) => {
    if (!files || files.length === 0) return;
    setQueryFile(files[0]);
    setErrorBanner(null);
  };

  const handleSearch = async (event: React.FormEvent) => {
    event.preventDefault();
    if (!queryFile) {
      setErrorBanner({
        title: "Selecione uma imagem",
        message: "Escolha uma imagem de consulta para iniciar a busca por similaridade.",
        isNotImplemented: false,
      });
      return;
    }

    setIsSearching(true);
    setErrorBanner(null);
    try {
      const response = await searchSimilarImages({
        file: queryFile,
        approach,
        topK,
      });
      setSearchResult(response);
    } catch (err) {
      if (err instanceof ApiClientError) {
        const isNotImplemented = err.status === 501 || err.code === "component_not_implemented";
        const owner =
          typeof err.details.owner === "string" ? ` Responsável: ${err.details.owner}.` : "";
        setErrorBanner({
          title: isNotImplemented ? "Módulo ainda não integrado" : "Não foi possível concluir a busca",
          message: `${err.message}${owner}`,
          isNotImplemented,
        });
      } else {
        setErrorBanner({
          title: "Erro de conexão",
          message: err instanceof Error ? err.message : "Erro inesperado ao consultar o servidor.",
          isNotImplemented: false,
        });
      }
      setSearchResult(null);
    } finally {
      setIsSearching(false);
    }
  };

  const approachReady = (() => {
    if (!systemStatus) return null;
    const extKey = approach === "traditional" ? "extractor_traditional" : "extractor_deep";
    const idxKey = approach === "traditional" ? "index_traditional" : "index_deep";
    const ext = systemStatus.components.find((c) => c.key === extKey);
    const idx = systemStatus.components.find((c) => c.key === idxKey);
    return ext?.status === "ready" && idx?.status === "ready";
  })();

  return (
    <div className="view-stack">
      <div className="view-intro">
        <div>
          <h2>Consulta visual</h2>
          <p>Envie uma imagem externa e compare a recuperação nas abordagens Tradicional e DINOv2.</p>
        </div>
        {approachReady !== null && (
          <span className={`status-pill ${approachReady ? "pill-ok" : "pill-warn"}`}>
            <span className={`status-dot ${approachReady ? "dot-ok" : "dot-warn"}`} aria-hidden="true" />
            {approachReady ? "Pronta para consulta" : "Aguardando módulo"}
          </span>
        )}
      </div>

      <section className="surface-card">
        <form onSubmit={handleSearch}>
          <div className="search-layout">
            <label className="dropzone" htmlFor="query-file-input">
              <input
                id="query-file-input"
                type="file"
                accept="image/jpeg,image/png,image/webp,image/bmp,image/tiff"
                className="sr-only"
                onChange={(e) => handleFileChange(e.target.files)}
              />
              {previewUrl ? (
                <div className="dropzone-preview">
                  <img src={previewUrl} alt="Pré-visualização da imagem de consulta" />
                  <span className="file-caption">{queryFile?.name}</span>
                </div>
              ) : (
                <div className="dropzone-empty">
                  <div className="dropzone-icon" aria-hidden="true">
                    <Upload size={20} strokeWidth={1.75} />
                  </div>
                  <strong>Escolher imagem de consulta</strong>
                  <span>JPEG, PNG, WEBP, BMP ou TIFF</span>
                </div>
              )}
            </label>

            <div className="controls-stack">
              <div className="control-group">
                <span className="control-label">Abordagem de extração</span>
                <div className="approach-segmented" role="group" aria-label="Abordagem de extração">
                  <button
                    type="button"
                    className={`approach-option ${approach === "traditional" ? "active" : ""}`}
                    onClick={() => setApproach("traditional")}
                  >
                    <strong>
                      <Layers size={15} strokeWidth={1.75} />
                      Tradicional
                    </strong>
                    <span>Segmentação e descritores</span>
                  </button>
                  <button
                    type="button"
                    className={`approach-option ${approach === "deep" ? "active" : ""}`}
                    onClick={() => setApproach("deep")}
                  >
                    <strong>
                      <Sparkles size={15} strokeWidth={1.75} />
                      DINOv2
                    </strong>
                    <span>Embeddings profundos</span>
                  </button>
                </div>
              </div>

              <div className="control-group">
                <label className="control-label" htmlFor="topk-input">
                  Quantidade de resultados ({topK})
                </label>
                <div className="topk-row">
                  <input
                    id="topk-input"
                    className="apple-range"
                    type="range"
                    min={1}
                    max={50}
                    value={topK}
                    onChange={(e) => setTopK(Number(e.target.value))}
                  />
                  <input
                    className="input-control topk-number"
                    type="number"
                    min={1}
                    max={100}
                    value={topK}
                    aria-label="Quantidade numérica de resultados"
                    onChange={(e) => {
                      const val = Math.max(1, Math.min(100, Number(e.target.value) || 1));
                      setTopK(val);
                    }}
                  />
                </div>
              </div>

              <button type="submit" className="btn btn-primary" disabled={isSearching}>
                <Search size={17} strokeWidth={1.75} />
                {isSearching ? "Consultando..." : "Buscar similares"}
              </button>
            </div>
          </div>
        </form>
      </section>

      {errorBanner && (
        <section
          className={`notice ${errorBanner.isNotImplemented ? "notice-warn" : "notice-error"}`}
          role="alert"
        >
          <AlertCircle size={20} strokeWidth={1.75} />
          <div>
            <strong>{errorBanner.title}</strong>
            <p>{errorBanner.message}</p>
          </div>
        </section>
      )}

      {searchResult && (
        <section className="surface-card">
          <div className="card-top">
            <div>
              <h3>Resultados por similaridade</h3>
              <p className="card-subtitle">
                {searchResult.extractor_name} • {searchResult.vector_dimension}D •{" "}
                {searchResult.results.length} de {searchResult.indexed_count} indexadas
              </p>
            </div>
          </div>

          <div className="telemetry-strip">
            <div className="telemetry-metric">
              <span>Decodificação</span>
              <strong>{searchResult.telemetry.decode_ms.toFixed(2)} ms</strong>
            </div>
            <div className="telemetry-metric">
              <span>Extração</span>
              <strong>{searchResult.telemetry.extraction_ms.toFixed(2)} ms</strong>
            </div>
            <div className="telemetry-metric">
              <span>Busca FAISS</span>
              <strong>{searchResult.telemetry.search_ms.toFixed(2)} ms</strong>
            </div>
            <div className="telemetry-metric">
              <span>Total servidor</span>
              <strong>{searchResult.telemetry.total_ms.toFixed(2)} ms</strong>
            </div>
          </div>

          {searchResult.results.length === 0 ? (
            <div className="empty-state">
              <ImageIcon size={24} strokeWidth={1.5} />
              <p>Nenhuma imagem retornada para esta consulta.</p>
            </div>
          ) : (
            <div className="media-grid">
              {searchResult.results.map((item) => (
                <article key={item.image.id} className="media-card">
                  <div className="media-frame">
                    <span className="rank-tag">#{item.rank}</span>
                    <img
                      src={resolveImageUrl(item.image.image_url)}
                      alt={item.image.label || item.image.original_filename}
                      loading="lazy"
                    />
                  </div>
                  <div className="media-body">
                    <h4 className="media-title" title={item.image.original_filename}>
                      {item.image.original_filename}
                    </h4>
                    <dl className="kv-grid">
                      <div>
                        <dt>Similaridade</dt>
                        <dd>{item.score.toFixed(4)}</dd>
                      </div>
                      <div>
                        <dt>Distância</dt>
                        <dd>{item.distance.toFixed(4)}</dd>
                      </div>
                      <div>
                        <dt>Rótulo</dt>
                        <dd>{item.image.label || "—"}</dd>
                      </div>
                      <div>
                        <dt>Resolução</dt>
                        <dd>{item.image.width}x{item.image.height}</dd>
                      </div>
                    </dl>
                  </div>
                </article>
              ))}
            </div>
          )}
        </section>
      )}
    </div>
  );
}
