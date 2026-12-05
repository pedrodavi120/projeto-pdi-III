export type ApproachType = "traditional" | "deep";
export type IndexScope = ApproachType | "both";

export interface ApiErrorPayload {
  code: string;
  message: string;
  details: Record<string, unknown>;
}

export interface ComponentStatus {
  key: string;
  name: string;
  owner: string;
  status: "ready" | "not_implemented";
  dimension: number | null;
  indexed_vectors: number | null;
  details: string | null;
}

export interface EnvironmentInfo {
  python_version: string;
  platform: string;
  cpu_count: number;
  memory_total_mb: number;
  process_rss_mb: number;
}

export interface CollectionStats {
  total_images: number;
  indexed_traditional: number;
  indexed_deep: number;
}

export interface SystemStatusResponse {
  status: "ready" | "partial";
  collection: CollectionStats;
  components: ComponentStatus[];
  environment: EnvironmentInfo;
}

export interface ImageMetadata {
  id: string;
  original_filename: string;
  label: string | null;
  category: string | null;
  mime_type: string;
  file_size_bytes: number;
  width: number;
  height: number;
  sha256: string;
  created_at: string;
  indexed_traditional: boolean;
  indexed_deep: boolean;
  image_url: string;
}

export interface CollectionListResponse {
  total: number;
  limit: number;
  offset: number;
  items: ImageMetadata[];
}

export interface UploadImagesResponse {
  uploaded_count: number;
  images: ImageMetadata[];
}

export interface IndexApproachResult {
  approach: ApproachType;
  processed_count: number;
  vector_dimension: number;
  extraction_total_ms: number;
  indexing_ms: number;
  total_ms: number;
  index_path: string;
}

export interface IndexBuildResponse {
  reports: IndexApproachResult[];
}

export interface SearchTelemetry {
  decode_ms: number;
  extraction_ms: number;
  search_ms: number;
  total_ms: number;
}

export interface SearchResultItem {
  rank: number;
  score: number;
  distance: number;
  image: ImageMetadata;
}

export interface SearchResponse {
  approach: ApproachType;
  extractor_name: string;
  index_name: string;
  vector_dimension: number;
  top_k_requested: number;
  collection_size: number;
  indexed_count: number;
  telemetry: SearchTelemetry;
  results: SearchResultItem[];
}
