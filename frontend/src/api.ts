// Typed client for the LedgerLens API. In dev, requests are same-origin and the
// Vite proxy forwards `/api` to the FastAPI backend (see vite.config.ts).

const BASE = (import.meta.env.VITE_API_BASE as string | undefined) ?? "";

export class ApiError extends Error {
  code?: string;
  status: number;
  constructor(message: string, status: number, code?: string) {
    super(message);
    this.code = code;
    this.status = status;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${BASE}${path}`, init);
  } catch {
    throw new ApiError("Cannot reach the API. Is the server running?", 0);
  }
  const raw = await res.text();
  const data = raw ? JSON.parse(raw) : null;
  if (!res.ok) {
    const err = data?.error;
    const message = err?.message ?? data?.detail ?? res.statusText;
    throw new ApiError(message, res.status, err?.code);
  }
  return data as T;
}

const json = (body: unknown): RequestInit => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

// ---- Types -------------------------------------------------------------- //

export interface ReadinessResponse {
  status: string;
  checks: Record<string, string>;
}

export interface DocumentItem {
  id: string;
  original_filename: string;
  processing_status: string;
  file_size: number;
  total_pages?: number | null;
  created_at: string;
  updated_at?: string;
}

export interface PaginatedDocuments {
  items: DocumentItem[];
  page: number;
  page_size: number;
  total: number;
  pages: number;
}

export interface SearchResultItem {
  result_type: string;
  id?: string;
  source_id?: string;
  document_id: string;
  page_number?: number | null;
  section_title?: string | null;
  title?: string | null;
  content: string;
  score?: number;
  semantic_score?: number;
  keyword_score?: number;
  hybrid_score?: number;
  rerank_score?: number;
  matched_terms?: string[];
  match_type?: string | null;
  ranking_signals?: Record<string, number>;
}

export interface QueryClassification {
  query_type: string;
  confidence: number;
  detected_years: number[];
  detected_numbers: string[];
  financial_terms: string[];
  requires_table: boolean;
  requires_calculation: boolean;
}

export interface SearchResponse {
  query: string;
  search_type?: string;
  count: number;
  results: SearchResultItem[];
  semantic_weight?: number;
  keyword_weight?: number;
  query_classification?: QueryClassification;
  effective_weights?: { semantic: number; keyword: number };
}

export interface Citation {
  source_type: string;
  source_id: string;
  page_number?: number | null;
  section_title?: string | null;
  title?: string | null;
  evidence_excerpt: string;
  source_marker: string;
}

export interface QuestionResponse {
  document_id: string;
  question: string;
  answer: string;
  query_type: string;
  confidence: number;
  citations: Citation[];
  retrieval: { candidate_count: number; evidence_count: number };
  no_answer: boolean;
}

export type SearchMode = "semantic" | "keyword" | "hybrid" | "reranked";

const SEARCH_PATHS: Record<SearchMode, string> = {
  semantic: "/api/v1/search",
  keyword: "/api/v1/search/keyword",
  hybrid: "/api/v1/search/hybrid",
  reranked: "/api/v1/search/reranked",
};

// ---- Endpoints ---------------------------------------------------------- //

export const api = {
  readiness: () => request<ReadinessResponse>("/api/v1/health/ready"),

  listDocuments: () =>
    request<PaginatedDocuments>("/api/v1/documents?page=1&page_size=50"),

  uploadDocument: (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return request<DocumentItem>("/api/v1/documents/upload", {
      method: "POST",
      body: form,
    });
  },

  deleteDocument: (id: string) =>
    request<void>(`/api/v1/documents/${id}`, { method: "DELETE" }),

  process: (id: string) => request(`/api/v1/documents/${id}/process`, json({})),
  generateChunks: (id: string) =>
    request(`/api/v1/documents/${id}/chunks/generate`, json({})),
  extractTables: (id: string) =>
    request(`/api/v1/documents/${id}/tables/extract`, json({})),
  generateSummaries: (id: string) =>
    request(`/api/v1/documents/${id}/tables/summaries/generate`, json({})),
  generateEmbeddings: (id: string) =>
    request(`/api/v1/documents/${id}/embeddings/generate`, json({})),

  search: (mode: SearchMode, documentId: string, query: string, topK: number) =>
    request<SearchResponse>(
      SEARCH_PATHS[mode],
      json({ document_id: documentId, query, top_k: topK }),
    ),

  ask: (documentId: string, question: string, topK: number) =>
    request<QuestionResponse>(
      "/api/v1/questions",
      json({ document_id: documentId, question, top_k: topK }),
    ),
};

export function resultKey(item: SearchResultItem, index: number): string {
  return item.id ?? item.source_id ?? `${item.result_type}-${index}`;
}

export function fmtScore(v?: number): string {
  return typeof v === "number" ? v.toFixed(3) : "—";
}
