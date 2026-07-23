import {
  AlertCircle,
  CheckCircle2,
  FileStack,
  FileText,
  Loader2,
  Play,
  Trash2,
  UploadCloud,
} from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { api, ApiError, type DocumentItem } from "../api";
import { AlertBanner } from "./ui/AlertBanner";
import { DocumentStatusBadge } from "./ui/DocumentStatusBadge";
import { EmptyState } from "./ui/EmptyState";
import { SkeletonDocRow } from "./ui/Skeleton";

interface Props {
  documents: DocumentItem[];
  loading: boolean;
  selectedId: string | null;
  onSelect: (id: string | null) => void;
  onDocumentsChanged: () => void | Promise<void>;
}

type StepStatus = "idle" | "running" | "done" | "error";

interface Step {
  key: string;
  label: string;
  run: (id: string) => Promise<unknown>;
}

const STEPS: Step[] = [
  { key: "process", label: "Process (extract text)", run: api.process },
  { key: "chunks", label: "Generate chunks", run: api.generateChunks },
  { key: "tables", label: "Extract tables", run: api.extractTables },
  { key: "summaries", label: "Summarize tables", run: api.generateSummaries },
  { key: "embeddings", label: "Generate embeddings", run: api.generateEmbeddings },
];

interface StepState {
  status: StepStatus;
  msg?: string;
}

function formatSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  const kb = bytes / 1024;
  if (kb < 1024) return `${kb.toFixed(0)} KB`;
  return `${(kb / 1024).toFixed(1)} MB`;
}

function formatRelativeDate(iso: string): string {
  const date = new Date(iso);
  const diffMs = Date.now() - date.getTime();
  const diffMin = Math.round(diffMs / 60000);
  if (diffMin < 1) return "just now";
  if (diffMin < 60) return `${diffMin}m ago`;
  const diffHr = Math.round(diffMin / 60);
  if (diffHr < 24) return `${diffHr}h ago`;
  const diffDay = Math.round(diffHr / 24);
  if (diffDay < 7) return `${diffDay}d ago`;
  return date.toLocaleDateString();
}

export default function DocumentsPanel({
  documents,
  loading,
  selectedId,
  onSelect,
  onDocumentsChanged,
}: Props) {
  const fileRef = useRef<HTMLInputElement>(null);
  const [uploading, setUploading] = useState(false);
  const [drag, setDrag] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [steps, setSteps] = useState<Record<string, StepState>>({});
  const [runningAll, setRunningAll] = useState(false);
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [deletingId, setDeletingId] = useState<string | null>(null);

  useEffect(() => {
    setSteps({});
    setError(null);
  }, [selectedId]);

  async function upload(file: File) {
    if (!file.name.toLowerCase().endsWith(".pdf")) {
      setError("Please choose a PDF file.");
      return;
    }
    setUploading(true);
    setError(null);
    try {
      const doc = await api.uploadDocument(file);
      await onDocumentsChanged();
      onSelect(doc.id);
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "Upload failed.");
    } finally {
      setUploading(false);
      if (fileRef.current) fileRef.current.value = "";
    }
  }

  async function handleDelete(id: string) {
    setDeletingId(id);
    setError(null);
    try {
      await api.deleteDocument(id);
      if (selectedId === id) onSelect(null);
      await onDocumentsChanged();
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "Delete failed.");
    } finally {
      setDeletingId(null);
      setConfirmDeleteId(null);
    }
  }

  async function runStep(step: Step, id: string): Promise<boolean> {
    setSteps((s) => ({ ...s, [step.key]: { status: "running" } }));
    try {
      await step.run(id);
      setSteps((s) => ({ ...s, [step.key]: { status: "done" } }));
      return true;
    } catch (e) {
      const msg = e instanceof ApiError ? e.message : "Failed";
      setSteps((s) => ({ ...s, [step.key]: { status: "error", msg } }));
      return false;
    }
  }

  async function runAll(id: string) {
    setRunningAll(true);
    for (const step of STEPS) {
      const ok = await runStep(step, id);
      if (!ok) break;
    }
    setRunningAll(false);
    await onDocumentsChanged();
  }

  const selected = documents.find((d) => d.id === selectedId) ?? null;
  const failedStep = Object.entries(steps).find(([, s]) => s.status === "error");

  return (
    <div className="card">
      <div className="card-header">
        <div>
          <div className="card-title">
            <FileStack size={17} />
            Documents
          </div>
          <p className="card-subtitle">Upload a financial PDF, then run the ingestion pipeline.</p>
        </div>
      </div>

      <input
        ref={fileRef}
        type="file"
        accept="application/pdf"
        className="hidden-input"
        onChange={(e) => e.target.files?.[0] && upload(e.target.files[0])}
      />
      <div
        className={`dropzone ${drag ? "drag" : ""}`}
        role="button"
        tabIndex={0}
        aria-label="Upload a PDF document"
        onClick={() => fileRef.current?.click()}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") fileRef.current?.click();
        }}
        onDragOver={(e) => {
          e.preventDefault();
          setDrag(true);
        }}
        onDragLeave={() => setDrag(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDrag(false);
          if (e.dataTransfer.files?.[0]) upload(e.dataTransfer.files[0]);
        }}
      >
        <div className="dropzone-icon">
          {uploading ? <Loader2 size={19} className="spin" /> : <UploadCloud size={19} />}
        </div>
        <div className="dropzone-title">
          {uploading ? "Uploading…" : "Click to upload or drop a PDF here"}
        </div>
        <div className="dropzone-sub">PDF files only</div>
      </div>

      {error && (
        <div className="mt-4">
          <AlertBanner tone="danger">{error}</AlertBanner>
        </div>
      )}

      <div className="doc-list">
        {loading &&
          documents.length === 0 &&
          Array.from({ length: 3 }).map((_, i) => <SkeletonDocRow key={i} />)}

        {!loading && documents.length === 0 && (
          <EmptyState
            icon={FileText}
            title="No documents yet"
            description="Upload a 10-K, 10-Q, or earnings report to get started."
          />
        )}

        {documents.map((d) => {
          const confirming = confirmDeleteId === d.id;
          const isDeleting = deletingId === d.id;
          return (
            <div
              key={d.id}
              className={`doc ${d.id === selectedId ? "active" : ""} ${confirming ? "confirm" : ""}`}
            >
              {confirming ? (
                <div className="doc-confirm">
                  <span className="doc-confirm-text">Delete "{d.original_filename}"?</span>
                  <div className="doc-confirm-actions">
                    <button
                      type="button"
                      className="btn btn-ghost btn-sm"
                      disabled={isDeleting}
                      onClick={() => setConfirmDeleteId(null)}
                    >
                      Cancel
                    </button>
                    <button
                      type="button"
                      className="btn btn-danger btn-sm"
                      disabled={isDeleting}
                      onClick={() => handleDelete(d.id)}
                    >
                      {isDeleting ? <Loader2 size={13} className="spin" /> : <Trash2 size={13} />}
                      Delete
                    </button>
                  </div>
                </div>
              ) : (
                <>
                  <button type="button" className="doc-select" onClick={() => onSelect(d.id)}>
                    <div className="doc-info">
                      <div className="doc-name">{d.original_filename}</div>
                      <div className="doc-meta">
                        {formatSize(d.file_size)} · {formatRelativeDate(d.created_at)}
                      </div>
                    </div>
                  </button>
                  <DocumentStatusBadge status={d.processing_status} />
                  <button
                    type="button"
                    className="icon-btn doc-delete-btn"
                    aria-label={`Delete ${d.original_filename}`}
                    onClick={() => setConfirmDeleteId(d.id)}
                  >
                    <Trash2 size={13} />
                  </button>
                </>
              )}
            </div>
          );
        })}
      </div>

      {selected && (
        <div className="pipeline">
          <div className="pipeline-head">
            <h3>Ingestion pipeline</h3>
            <button
              type="button"
              className="btn btn-primary btn-sm"
              disabled={runningAll}
              onClick={() => runAll(selected.id)}
            >
              {runningAll ? <Loader2 size={13} className="spin" /> : <Play size={13} />}
              {runningAll ? "Running…" : "Run all"}
            </button>
          </div>
          <div className="pipeline-list">
            {STEPS.map((step) => {
              const st = steps[step.key]?.status ?? "idle";
              return (
                <div key={step.key} className={`step ${st}`}>
                  <span className="step-icon">
                    {st === "running" && <Loader2 size={12} className="spin" />}
                    {st === "done" && <CheckCircle2 size={12} />}
                    {st === "error" && <AlertCircle size={12} />}
                    {st === "idle" && <span style={{ width: 6, height: 6, borderRadius: "50%", background: "currentColor" }} />}
                  </span>
                  <span className="step-label">{step.label}</span>
                  <span className="step-action">
                    {st === "done" && <span className="step-status">Done</span>}
                    {st === "error" && (
                      <span className="step-status" title={steps[step.key]?.msg}>
                        Failed
                      </span>
                    )}
                    {st === "idle" && !runningAll && (
                      <button
                        type="button"
                        className="btn btn-ghost btn-sm"
                        onClick={() => runStep(step, selected.id).then(() => onDocumentsChanged())}
                      >
                        Run
                      </button>
                    )}
                  </span>
                </div>
              );
            })}
          </div>
          {failedStep && (
            <div className="mt-4">
              <AlertBanner tone="danger">{failedStep[1].msg}</AlertBanner>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
