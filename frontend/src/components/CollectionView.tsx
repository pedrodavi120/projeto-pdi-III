import { useCallback, useEffect, useState } from "react";
import { AlertCircle, CheckCircle2, Image as ImageIcon, Layers, RefreshCw, Trash2, Upload } from "lucide-react";
import {
  ApiClientError,
  buildCollectionIndex,
  deleteCollectionImage,
  fetchCollectionImages,
  resolveImageUrl,
  uploadCollectionImages,
} from "../api/client";
import type { ImageMetadata, IndexApproachResult, IndexScope } from "../types/api";

interface CollectionViewProps {
  onCollectionChanged: () => void;
}

export function CollectionView({ onCollectionChanged }: CollectionViewProps) {
  const [images, setImages] = useState<ImageMetadata[]>([]);
  const [total, setTotal] = useState(0);
  const [isLoading, setIsLoading] = useState(true);
  const [selectedFiles, setSelectedFiles] = useState<File[]>([]);
  const [label, setLabel] = useState("");
  const [category, setCategory] = useState("");
  const [isUploading, setIsUploading] = useState(false);
  const [indexingScope, setIndexingScope] = useState<IndexScope | null>(null);
  const [feedback, setFeedback] = useState<{
    type: "success" | "warn" | "error";
    title: string;
    message: string;
  } | null>(null);
  const [indexReports, setIndexReports] = useState<IndexApproachResult[]>([]);

  const loadImages = useCallback(async () => {
    setIsLoading(true);
    try {
      const data = await fetchCollectionImages({ limit: 100, offset: 0 });
      setImages(data.items);
      setTotal(data.total);
    } catch (err) {
      setFeedback({
        type: "error",
        title: "Erro ao carregar coleção",
        message: err instanceof Error ? err.message : "Falha ao listar imagens.",
      });
    } finally {
      setIsLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadImages();
  }, [loadImages]);

  const handleUpload = async (event: React.FormEvent) => {
    event.preventDefault();
    if (selectedFiles.length === 0) {
      setFeedback({
        type: "warn",
        title: "Nenhum arquivo selecionado",
        message: "Escolha uma ou mais imagens para adicionar à coleção.",
      });
      return;
    }

    setIsUploading(true);
    setFeedback(null);
    try {
      const res = await uploadCollectionImages({
        files: selectedFiles,
        label,
        category,
      });
      setSelectedFiles([]);
      setLabel("");
      setCategory("");
      setFeedback({
        type: "success",
        title: "Imagens adicionadas",
        message: `${res.uploaded_count} imagem(ns) armazenada(s) com sucesso.`,
      });
      await loadImages();
      onCollectionChanged();
    } catch (err) {
      setFeedback({
        type: "error",
        title: "Falha no envio",
        message: err instanceof Error ? err.message : "Erro ao enviar imagens.",
      });
    } finally {
      setIsUploading(false);
    }
  };

  const handleDelete = async (imageId: string, filename: string) => {
    setFeedback(null);
    try {
      await deleteCollectionImage(imageId);
      setFeedback({
        type: "success",
        title: "Imagem removida",
        message: `'${filename}' foi excluída da coleção.`,
      });
      await loadImages();
      onCollectionChanged();
    } catch (err) {
      setFeedback({
        type: "error",
        title: "Falha ao remover imagem",
        message: err instanceof Error ? err.message : "Erro ao excluir registro.",
      });
    }
  };

  const handleBuildIndex = async (scope: IndexScope) => {
    setIndexingScope(scope);
    setFeedback(null);
    setIndexReports([]);
    try {
      const res = await buildCollectionIndex(scope);
      setIndexReports(res.reports);
      setFeedback({
        type: "success",
        title: "Indexação concluída",
        message: `Índice(s) atualizado(s) para ${res.reports.length} abordagem(ns).`,
      });
      await loadImages();
      onCollectionChanged();
    } catch (err) {
      if (
        err instanceof ApiClientError &&
        (err.status === 501 || err.code === "component_not_implemented")
      ) {
        const owner =
          typeof err.details.owner === "string" ? ` Responsável: ${err.details.owner}.` : "";
        setFeedback({
          type: "warn",
          title: "Módulo ainda não integrado",
          message: `${err.message}${owner}`,
        });
      } else {
        setFeedback({
          type: "error",
          title: "Erro na indexação",
          message: err instanceof Error ? err.message : "Falha ao indexar coleção.",
        });
      }
    } finally {
      setIndexingScope(null);
    }
  };

  return (
    <div className="view-stack">
      <div className="view-intro">
        <div>
          <h2>Coleção e indexação</h2>
          <p>Gerencie o acervo de referência e construa os índices vetoriais por abordagem.</p>
        </div>
        <span className="status-pill pill-neutral">{total} imagens</span>
      </div>

      <section className="surface-card">
        <div className="card-top">
          <div>
            <h3>Adicionar imagens</h3>
            <p className="card-subtitle">Envie arquivos em lote com rótulo e categoria opcionais.</p>
          </div>
        </div>

        <form onSubmit={handleUpload}>
          <div className="upload-grid">
            <div className="control-group">
              <label className="control-label" htmlFor="collection-files">
                Arquivos
              </label>
              <input
                id="collection-files"
                className="input-control"
                type="file"
                multiple
                accept="image/jpeg,image/png,image/webp,image/bmp,image/tiff"
                onChange={(e) => setSelectedFiles(Array.from(e.target.files ?? []))}
              />
            </div>

            <div className="control-group">
              <label className="control-label" htmlFor="collection-label">
                Rótulo
              </label>
              <input
                id="collection-label"
                className="input-control"
                type="text"
                placeholder="Ex.: folha_saudavel"
                value={label}
                onChange={(e) => setLabel(e.target.value)}
              />
            </div>

            <div className="control-group">
              <label className="control-label" htmlFor="collection-category">
                Categoria
              </label>
              <input
                id="collection-category"
                className="input-control"
                type="text"
                placeholder="Ex.: classe_a"
                value={category}
                onChange={(e) => setCategory(e.target.value)}
              />
            </div>
          </div>

          <div className="actions-row">
            <button type="submit" className="btn btn-primary" disabled={isUploading}>
              <Upload size={17} strokeWidth={1.75} />
              {isUploading
                ? "Enviando..."
                : selectedFiles.length > 0
                  ? `Enviar ${selectedFiles.length} arquivo(s)`
                  : "Adicionar à coleção"}
            </button>
          </div>
        </form>
      </section>

      <section className="surface-card">
        <div className="card-top">
          <div>
            <h3>Indexação vetorial</h3>
            <p className="card-subtitle">Extrai descritores e grava o índice FAISS da coleção.</p>
          </div>
        </div>

        <div className="actions-row">
          <button
            type="button"
            className="btn btn-secondary"
            disabled={indexingScope !== null}
            onClick={() => void handleBuildIndex("traditional")}
          >
            <Layers size={16} strokeWidth={1.75} />
            {indexingScope === "traditional" ? "Indexando..." : "Indexar Tradicional"}
          </button>
          <button
            type="button"
            className="btn btn-secondary"
            disabled={indexingScope !== null}
            onClick={() => void handleBuildIndex("deep")}
          >
            <Layers size={16} strokeWidth={1.75} />
            {indexingScope === "deep" ? "Indexando..." : "Indexar DINOv2"}
          </button>
          <button
            type="button"
            className="btn btn-primary"
            disabled={indexingScope !== null}
            onClick={() => void handleBuildIndex("both")}
          >
            <RefreshCw size={16} strokeWidth={1.75} />
            {indexingScope === "both" ? "Indexando..." : "Indexar ambas"}
          </button>
        </div>

        {indexReports.length > 0 && (
          <div className="reports-grid">
            {indexReports.map((rep) => (
              <div key={rep.approach} className="report-tile">
                <strong>Abordagem: {rep.approach}</strong>
                <span>
                  {rep.processed_count} imagens • {rep.vector_dimension}D
                </span>
                <span>
                  Extração {rep.extraction_total_ms.toFixed(1)} ms • Índice {rep.indexing_ms.toFixed(1)} ms
                </span>
                <span>Total: {rep.total_ms.toFixed(1)} ms</span>
              </div>
            ))}
          </div>
        )}
      </section>

      {feedback && (
        <section
          className={`notice ${
            feedback.type === "success"
              ? "notice-ok"
              : feedback.type === "warn"
                ? "notice-warn"
                : "notice-error"
          }`}
          role="alert"
        >
          {feedback.type === "success" ? (
            <CheckCircle2 size={20} strokeWidth={1.75} />
          ) : (
            <AlertCircle size={20} strokeWidth={1.75} />
          )}
          <div>
            <strong>{feedback.title}</strong>
            <p>{feedback.message}</p>
          </div>
        </section>
      )}

      <section className="surface-card">
        <div className="card-top">
          <h3>Imagens armazenadas</h3>
          <button type="button" className="btn btn-ghost" onClick={() => void loadImages()}>
            <RefreshCw size={15} strokeWidth={1.75} />
            Atualizar
          </button>
        </div>

        {isLoading ? (
          <div className="empty-state">
            <p>Carregando coleção...</p>
          </div>
        ) : images.length === 0 ? (
          <div className="empty-state">
            <ImageIcon size={24} strokeWidth={1.5} />
            <p>Nenhuma imagem cadastrada. Envie imagens acima para começar.</p>
          </div>
        ) : (
          <div className="media-grid">
            {images.map((img) => (
              <article key={img.id} className="media-card">
                <div className="media-frame">
                  <img
                    src={resolveImageUrl(img.image_url)}
                    alt={img.label || img.original_filename}
                    loading="lazy"
                  />
                </div>
                <div className="media-body">
                  <h4 className="media-title" title={img.original_filename}>
                    {img.original_filename}
                  </h4>
                  <dl className="kv-grid">
                    <div>
                      <dt>Dimensões</dt>
                      <dd>{img.width}x{img.height}</dd>
                    </div>
                    <div>
                      <dt>Tamanho</dt>
                      <dd>{(img.file_size_bytes / 1024).toFixed(1)} KB</dd>
                    </div>
                    <div>
                      <dt>Rótulo</dt>
                      <dd>{img.label || "—"}</dd>
                    </div>
                    <div>
                      <dt>Categoria</dt>
                      <dd>{img.category || "—"}</dd>
                    </div>
                  </dl>

                  <div className="badge-row">
                    <span className={`mini-pill ${img.indexed_traditional ? "ready" : "pending"}`}>
                      PDI: {img.indexed_traditional ? "Indexada" : "Pendente"}
                    </span>
                    <span className={`mini-pill ${img.indexed_deep ? "ready" : "pending"}`}>
                      DINOv2: {img.indexed_deep ? "Indexada" : "Pendente"}
                    </span>
                  </div>

                  <button
                    type="button"
                    className="btn btn-danger-subtle"
                    onClick={() => void handleDelete(img.id, img.original_filename)}
                  >
                    <Trash2 size={15} strokeWidth={1.75} />
                    Remover
                  </button>
                </div>
              </article>
            ))}
          </div>
        )}
      </section>
    </div>
  );
}
