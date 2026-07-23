import { FileSearch, FileText, Search, SearchX, Table2 } from "lucide-react";
import { useState } from "react";
import {
  api,
  ApiError,
  fmtScore,
  resultKey,
  type SearchMode,
  type SearchResponse,
  type SearchResultItem,
} from "../api";
import { AlertBanner } from "./ui/AlertBanner";
import { EmptyState } from "./ui/EmptyState";
import { NumberStepper } from "./ui/NumberStepper";
import { SkeletonResultCard } from "./ui/Skeleton";

const MODES: { key: SearchMode; label: string }[] = [
  { key: "semantic", label: "Semantic" },
  { key: "keyword", label: "Keyword" },
  { key: "hybrid", label: "Hybrid" },
  { key: "reranked", label: "Reranked" },
];

function ResultCard({ item }: { item: SearchResultItem }) {
  const isTable = item.result_type === "table_summary";
  return (
    <div className="result">
      <div className="top">
        <span className={`pill ${isTable ? "pill-teal" : "pill-primary"}`}>
          {isTable ? <Table2 size={11} /> : <FileText size={11} />}
          {isTable ? "Table" : "Text"}
        </span>
        {item.page_number != null && <span className="pill pill-neutral">p.{item.page_number}</span>}
        {item.section_title && <span className="pill pill-neutral">{item.section_title}</span>}
        {item.title && <span className="title-text">{item.title}</span>}
      </div>
      <div className="content">{item.content}</div>
      <div className="scores">
        {typeof item.score === "number" && (
          <span className="pill pill-neutral">score {fmtScore(item.score)}</span>
        )}
        {typeof item.semantic_score === "number" && (
          <span className="pill pill-primary">sem {fmtScore(item.semantic_score)}</span>
        )}
        {typeof item.keyword_score === "number" && (
          <span className="pill pill-teal">kw {fmtScore(item.keyword_score)}</span>
        )}
        {typeof item.hybrid_score === "number" && (
          <span className="pill pill-neutral">hybrid {fmtScore(item.hybrid_score)}</span>
        )}
        {typeof item.rerank_score === "number" && (
          <span className="pill pill-violet">rerank {fmtScore(item.rerank_score)}</span>
        )}
        {item.match_type && <span className="pill pill-teal">{item.match_type}</span>}
      </div>
      {item.matched_terms && item.matched_terms.length > 0 && (
        <div className="terms">
          {item.matched_terms.map((t, i) => (
            <span key={i} className="term">
              {t}
            </span>
          ))}
        </div>
      )}
    </div>
  );
}

export default function SearchPanel({ documentId }: { documentId: string | null }) {
  const [mode, setMode] = useState<SearchMode>("hybrid");
  const [query, setQuery] = useState("");
  const [topK, setTopK] = useState(5);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [data, setData] = useState<SearchResponse | null>(null);

  async function run() {
    if (!documentId || !query.trim()) return;
    setLoading(true);
    setError(null);
    try {
      setData(await api.search(mode, documentId, query.trim(), topK));
    } catch (e) {
      setData(null);
      setError(e instanceof ApiError ? e.message : "Search failed.");
    } finally {
      setLoading(false);
    }
  }

  const cls = data?.query_classification;

  return (
    <div className="card">
      <div className="card-header">
        <div>
          <div className="card-title">
            <Search size={17} />
            Search
          </div>
          <p className="card-subtitle">
            Retrieve relevant text chunks and tables from the selected document.
          </p>
        </div>
        <div className="segmented" role="tablist" aria-label="Search mode">
          {MODES.map((m) => (
            <button
              key={m.key}
              role="tab"
              aria-selected={mode === m.key}
              className={mode === m.key ? "active" : ""}
              onClick={() => setMode(m.key)}
            >
              {m.label}
            </button>
          ))}
        </div>
      </div>

      <div className="form-row">
        <div className="field">
          <label className="field-label" htmlFor="search-query">
            Query
          </label>
          <input
            id="search-query"
            type="text"
            placeholder="e.g. net income in 2025"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && run()}
          />
        </div>
        <div className="field shrink">
          <label className="field-label" htmlFor="search-topk">
            Top K
          </label>
          <NumberStepper id="search-topk" value={topK} onChange={setTopK} min={1} max={50} />
        </div>
        <button
          type="button"
          className="btn btn-primary"
          disabled={!documentId || !query.trim() || loading}
          onClick={run}
        >
          <Search size={14} />
          {loading ? "Searching…" : "Search"}
        </button>
      </div>

      {!documentId && (
        <div className="mt-4">
          <AlertBanner tone="info">Select a document first.</AlertBanner>
        </div>
      )}
      {error && (
        <div className="mt-4">
          <AlertBanner tone="danger">{error}</AlertBanner>
        </div>
      )}

      {cls && (
        <div className="classify">
          <span className="pill pill-primary">type: {cls.query_type}</span>
          <span className="pill pill-neutral">confidence {cls.confidence.toFixed(2)}</span>
          {data?.effective_weights && (
            <span className="pill pill-neutral">
              weights sem {data.effective_weights.semantic.toFixed(2)} / kw{" "}
              {data.effective_weights.keyword.toFixed(2)}
            </span>
          )}
          {cls.financial_terms.length > 0 && (
            <span className="muted">terms: {cls.financial_terms.join(", ")}</span>
          )}
        </div>
      )}

      {loading && (
        <div className="results">
          {Array.from({ length: 3 }).map((_, i) => (
            <SkeletonResultCard key={i} />
          ))}
        </div>
      )}

      {!loading && data && (
        <div className="results">
          {data.results.length === 0 ? (
            <EmptyState
              icon={SearchX}
              title="No results"
              description="Try a different query or search mode."
            />
          ) : (
            data.results.map((item, i) => <ResultCard key={resultKey(item, i)} item={item} />)
          )}
        </div>
      )}

      {!loading && !data && documentId && (
        <EmptyState
          icon={FileSearch}
          title="Ready to search"
          description="Enter a question above to retrieve relevant passages and tables."
        />
      )}
    </div>
  );
}
