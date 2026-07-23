import { FileText, MessageSquareText, Sparkles, Table2 } from "lucide-react";
import { useState } from "react";
import { api, ApiError, type QuestionResponse } from "../api";
import { AlertBanner } from "./ui/AlertBanner";
import { EmptyState } from "./ui/EmptyState";
import { NumberStepper } from "./ui/NumberStepper";
import { Skeleton } from "./ui/Skeleton";

function AnswerSkeleton() {
  return (
    <div className="answer" aria-hidden="true">
      <div className="meta">
        <Skeleton width={80} height={20} radius="999px" />
        <Skeleton width={110} height={20} radius="999px" />
      </div>
      <Skeleton height={13} />
      <Skeleton height={13} width="92%" className="mt-xs" />
      <Skeleton height={13} width="80%" className="mt-xs" />
    </div>
  );
}

export default function QaPanel({ documentId }: { documentId: string | null }) {
  const [question, setQuestion] = useState("");
  const [topK, setTopK] = useState(8);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [data, setData] = useState<QuestionResponse | null>(null);

  async function ask() {
    if (!documentId || !question.trim()) return;
    setLoading(true);
    setError(null);
    try {
      setData(await api.ask(documentId, question.trim(), topK));
    } catch (e) {
      setData(null);
      setError(e instanceof ApiError ? e.message : "Question answering failed.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="card">
      <div className="card-header">
        <div>
          <div className="card-title">
            <MessageSquareText size={17} />
            Ask a question
          </div>
          <p className="card-subtitle">
            Grounded answers from the document only, with page-level citations.
          </p>
        </div>
      </div>

      <div className="field">
        <label className="field-label" htmlFor="qa-question">
          Question
        </label>
        <textarea
          id="qa-question"
          placeholder="e.g. How did revenue and net income change between 2024 and 2025?"
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
        />
      </div>

      <div className="form-row mt-4">
        <div className="field shrink">
          <label className="field-label" htmlFor="qa-topk">
            Top K
          </label>
          <NumberStepper id="qa-topk" value={topK} onChange={setTopK} min={1} max={20} />
        </div>
        <button
          type="button"
          className="btn btn-primary"
          disabled={!documentId || !question.trim() || loading}
          onClick={ask}
        >
          <Sparkles size={14} />
          {loading ? "Thinking…" : "Ask"}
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

      {loading && <AnswerSkeleton />}

      {!loading && data && (
        <div className="answer">
          <div className="meta">
            <span className={`pill ${data.no_answer ? "pill-warning" : "pill-success"}`}>
              {data.no_answer ? "No answer" : data.query_type}
            </span>
            {!data.no_answer && (
              <span className="pill pill-neutral">confidence {data.confidence.toFixed(2)}</span>
            )}
            <span className="pill pill-neutral">
              evidence {data.retrieval.evidence_count}/{data.retrieval.candidate_count}
            </span>
          </div>
          <div className="txt">{data.answer}</div>

          {data.citations.length > 0 && (
            <>
              <div className="citations-title">Citations</div>
              {data.citations.map((c, i) => (
                <div key={i} className="citation">
                  <span className="marker">[{c.source_marker}]</span>
                  <div>
                    <div className="citation-head">
                      {c.source_type === "table" ? <Table2 size={13} /> : <FileText size={13} />}
                      {c.source_type === "table" ? "Table" : "Paragraph"}
                      {c.page_number != null && <span className="muted">· p.{c.page_number}</span>}
                      {c.section_title && <span className="muted">· {c.section_title}</span>}
                      {c.title && <span className="muted">· {c.title}</span>}
                    </div>
                    <div className="citation-excerpt">{c.evidence_excerpt}</div>
                  </div>
                </div>
              ))}
            </>
          )}
        </div>
      )}

      {!loading && !data && documentId && (
        <EmptyState
          icon={Sparkles}
          title="Ask anything about this document"
          description="Answers are grounded in the retrieved evidence and cite page numbers."
        />
      )}
    </div>
  );
}
