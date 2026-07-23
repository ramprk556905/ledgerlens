import { BarChart3, MessageSquare, Moon, Search, Sun } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { api, type DocumentItem, type ReadinessResponse } from "./api";
import { AlertBanner } from "./components/ui/AlertBanner";
import DocumentsPanel from "./components/DocumentsPanel";
import SearchPanel from "./components/SearchPanel";
import QaPanel from "./components/QaPanel";
import { useTheme } from "./hooks/useTheme";

function HealthPill({ health }: { health: ReadinessResponse | null }) {
  if (!health) {
    return (
      <span className="pill pill-neutral">
        <span className="dot dot-warning" /> Connecting…
      </span>
    );
  }
  const ready = health.status === "ready";
  const aiReady = health.checks.embedding_provider === "configured";
  return (
    <>
      <span className={`pill ${ready ? "pill-success" : "pill-danger"}`}>
        <span className={`dot ${ready ? "dot-success" : "dot-danger"}`} />
        {ready ? "API ready" : "Not ready"}
      </span>
      <span className={`pill ${aiReady ? "pill-primary" : "pill-neutral"}`}>
        {aiReady ? "AI ready" : "Keyword-only"}
      </span>
    </>
  );
}

type Tab = "search" | "ask";

export default function App() {
  const { theme, toggleTheme } = useTheme();
  const [documents, setDocuments] = useState<DocumentItem[]>([]);
  const [documentsLoading, setDocumentsLoading] = useState(true);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [health, setHealth] = useState<ReadinessResponse | null>(null);
  const [tab, setTab] = useState<Tab>("search");

  const refreshDocuments = useCallback(async () => {
    try {
      const page = await api.listDocuments();
      setDocuments(page.items);
      setSelectedId((cur) => cur ?? page.items[0]?.id ?? null);
    } catch {
      /* surfaced elsewhere; keep the shell alive */
    } finally {
      setDocumentsLoading(false);
    }
  }, []);

  useEffect(() => {
    api
      .readiness()
      .then(setHealth)
      .catch(() => setHealth({ status: "not_ready", checks: {} }));
    void refreshDocuments();
  }, [refreshDocuments]);

  const aiDisabled = health?.checks.embedding_provider !== "configured";

  return (
    <div className="shell">
      <header className="topbar">
        <div className="container topbar-inner">
          <div className="brand">
            <div className="brand-mark">
              <BarChart3 size={19} strokeWidth={2.25} />
            </div>
            <div className="brand-text">
              <strong>LedgerLens</strong>
              <span>Table-aware financial document intelligence</span>
            </div>
          </div>
          <div className="topbar-actions">
            <HealthPill health={health} />
            <button
              type="button"
              className="icon-btn"
              aria-label={theme === "dark" ? "Switch to light theme" : "Switch to dark theme"}
              onClick={toggleTheme}
            >
              {theme === "dark" ? <Sun size={17} /> : <Moon size={17} />}
            </button>
          </div>
        </div>
      </header>

      <div className="container">
        {aiDisabled && health && (
          <div className="mt-4">
            <AlertBanner tone="warning">
              No embedding/answer provider configured (<code>OPENAI_API_KEY</code> is unset).
              Upload, processing, and <strong>keyword search</strong> work now — semantic, hybrid,
              reranked search, and question answering need a key.
            </AlertBanner>
          </div>
        )}
      </div>

      <main className="container layout">
        <aside>
          <DocumentsPanel
            documents={documents}
            loading={documentsLoading}
            selectedId={selectedId}
            onSelect={setSelectedId}
            onDocumentsChanged={refreshDocuments}
          />
        </aside>

        <section>
          <nav className="tabs-nav" role="tablist" aria-label="Workspace">
            <button
              role="tab"
              aria-selected={tab === "search"}
              className={tab === "search" ? "active" : ""}
              onClick={() => setTab("search")}
            >
              <Search size={15} /> Search
            </button>
            <button
              role="tab"
              aria-selected={tab === "ask"}
              className={tab === "ask" ? "active" : ""}
              onClick={() => setTab("ask")}
            >
              <MessageSquare size={15} /> Ask
            </button>
          </nav>
          <div role="tabpanel">
            {tab === "search" ? (
              <SearchPanel documentId={selectedId} />
            ) : (
              <QaPanel documentId={selectedId} />
            )}
          </div>
        </section>
      </main>

      <footer className="footer">LedgerLens — grounded answers with page-level citations.</footer>
    </div>
  );
}
