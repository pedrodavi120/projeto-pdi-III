import type {
  ApiErrorPayload,
  ApproachType,
  CollectionListResponse,
  IndexBuildResponse,
  IndexScope,
  SearchResponse,
  SystemStatusResponse,
  UploadImagesResponse,
} from "../types/api";

const RAW_BASE = import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000";
export const API_BASE_URL = String(RAW_BASE).replace(/\/+$/, "");

export class ApiClientError extends Error {
  readonly status: number;
  readonly code: string;
  readonly details: Record<string, unknown>;

  constructor(status: number, payload: ApiErrorPayload) {
    super(payload.message);
    this.name = "ApiClientError";
    this.status = status;
    this.code = payload.code;
    this.details = payload.details;
  }
}

export function resolveImageUrl(imageUrl: string): string {
  if (/^https?:\/\//i.test(imageUrl)) {
    return imageUrl;
  }
  const path = imageUrl.startsWith("/") ? imageUrl : `/${imageUrl}`;
  return `${API_BASE_URL}${path}`;
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, init);
  } catch (err) {
    const reason = err instanceof Error ? err.message : "Falha de conexão";
    throw new ApiClientError(0, {
      code: "network_error",
      message: `Não foi possível conectar ao servidor (${API_BASE_URL}): ${reason}`,
      details: {},
    });
  }

  if (!response.ok) {
    let payload: ApiErrorPayload = {
      code: "http_error",
      message: `Erro HTTP ${response.status} ao acessar ${path}.`,
      details: {},
    };
    try {
      const parsed = (await response.json()) as Partial<ApiErrorPayload>;
      if (parsed && typeof parsed.message === "string") {
        payload = {
          code: typeof parsed.code === "string" ? parsed.code : "http_error",
          message: parsed.message,
          details:
            parsed.details && typeof parsed.details === "object"
              ? parsed.details
              : {},
        };
      }
    } catch {
      // corpo não veio em JSON, mantém fallback
    }
    throw new ApiClientError(response.status, payload);
  }

  return (await response.json()) as T;
}

export function fetchSystemStatus(): Promise<SystemStatusResponse> {
  return requestJson<SystemStatusResponse>("/api/v1/system/status");
}

export function fetchCollectionImages(params?: {
  limit?: number;
  offset?: number;
  label?: string;
  category?: string;
}): Promise<CollectionListResponse> {
  const qs = new URLSearchParams();
  if (params?.limit !== undefined) qs.set("limit", String(params.limit));
  if (params?.offset !== undefined) qs.set("offset", String(params.offset));
  if (params?.label) qs.set("label", params.label);
  if (params?.category) qs.set("category", params.category);
  const query = qs.toString();
  return requestJson<CollectionListResponse>(
    `/api/v1/collection/images${query ? `?${query}` : ""}`
  );
}

export function uploadCollectionImages(params: {
  files: File[];
  label?: string;
  category?: string;
}): Promise<UploadImagesResponse> {
  const form = new FormData();
  for (const file of params.files) {
    form.append("files", file);
  }
  if (params.label && params.label.trim()) {
    form.append("label", params.label.trim());
  }
  if (params.category && params.category.trim()) {
    form.append("category", params.category.trim());
  }
  return requestJson<UploadImagesResponse>("/api/v1/collection/images", {
    method: "POST",
    body: form,
  });
}

export function deleteCollectionImage(imageId: string): Promise<{ deleted: boolean; image_id: string }> {
  return requestJson<{ deleted: boolean; image_id: string }>(
    `/api/v1/collection/images/${encodeURIComponent(imageId)}`,
    { method: "DELETE" }
  );
}

export function buildCollectionIndex(approach: IndexScope): Promise<IndexBuildResponse> {
  return requestJson<IndexBuildResponse>("/api/v1/collection/index", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ approach }),
  });
}

export function searchSimilarImages(params: {
  file: File;
  approach: ApproachType;
  topK: number;
}): Promise<SearchResponse> {
  const form = new FormData();
  form.append("file", params.file);
  form.append("approach", params.approach);
  form.append("top_k", String(params.topK));
  return requestJson<SearchResponse>("/api/v1/search", {
    method: "POST",
    body: form,
  });
}
