import React, { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import "./style.css";

type Ticket = {
  id: number;
  message: string;
  category: string;
  status: string;
  created_at: string;
  approved_response: string | null;
  customer_name?: string;
  summary?: string;
  draft_response?: string;
  sources?: { title: string; source: string; content: string; score: number }[];
  order?: { id: string; product_name: string; status: string } | null;
  tool_log?: { tool: string; error?: string }[];
};
const apiBase = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

function App() {
  const [mode, setMode] = useState<"customer" | "operator">("customer");
  const [keyInput, setKeyInput] = useState("");
  const [key, setKey] = useState("");
  const [tickets, setTickets] = useState<Ticket[]>([]);
  const [selected, setSelected] = useState<Ticket | null>(null);
  const [message, setMessage] = useState("");
  const [draft, setDraft] = useState("");
  const [status, setStatus] = useState("");
  const [category, setCategory] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const path = mode === "customer" ? "/customer" : "/operator";
  function switchMode(next: "customer" | "operator") {
    if (next === mode) return;
    setMode(next);
    setKey("");
    setKeyInput("");
    setTickets([]);
    setSelected(null);
    setError("");
  }
  async function request(url: string, options: RequestInit = {}) {
    const response = await fetch(apiBase + url, {
      ...options,
      headers: {
        Authorization: `Bearer ${key}`,
        "Content-Type": "application/json",
        ...options.headers,
      },
    });
    if (!response.ok) {
      const message =
        response.status === 401
          ? "Enter a valid access key."
          : response.status === 403
            ? mode === "operator"
              ? "This key cannot access Operator tickets. Enter the operator key."
              : "This key cannot access Customer tickets. Enter a customer key."
            : `Request failed (${response.status}).`;
      throw new Error(message);
    }
    return response.json();
  }
  async function refresh() {
    if (!key) {
      setTickets([]);
      return;
    }
    setBusy(true);
    setError("");
    try {
      const query =
        mode === "operator"
          ? `?${new URLSearchParams([...(status ? [["status", status]] : []), ...(category ? [["category", category]] : [])]).toString()}`
          : "";
      setTickets(await request(`${path}/tickets${query}`));
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }
  useEffect(() => {
    void refresh();
    setSelected(null);
  }, [mode, key, status, category]);
  async function open(ticket: Ticket) {
    if (mode === "customer") {
      setSelected(ticket);
      return;
    }
    setBusy(true);
    setError("");
    try {
      const detail = await request(`${path}/tickets/${ticket.id}`);
      setSelected(detail);
      setDraft(detail.draft_response || "");
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }
  async function submit(event: React.FormEvent) {
    event.preventDefault();
    setBusy(true);
    setError("");
    try {
      await request("/customer/tickets", {
        method: "POST",
        body: JSON.stringify({ message }),
      });
      setMessage("");
      await refresh();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }
  async function review(action: "approve" | "reject" | "escalate") {
    if (!selected) return;
    setBusy(true);
    setError("");
    try {
      const detail = await request(`/operator/tickets/${selected.id}/review`, {
        method: "POST",
        body: JSON.stringify({
          action,
          response: action === "approve" ? draft : undefined,
        }),
      });
      setSelected(detail);
      await refresh();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }
  return (
    <div className="app">
      <header>
        <div className="brand">
          <span className="mark">N</span>
          <span>
            Northstar <strong>Support</strong>
          </span>
        </div>
        <nav>
          <button
            className={mode === "customer" ? "active" : ""}
            onClick={() => switchMode("customer")}
          >
            Customer
          </button>
          <button
            className={mode === "operator" ? "active" : ""}
            onClick={() => switchMode("operator")}
          >
            Operator
          </button>
        </nav>
      </header>
      <main>
        <div className="heading">
          <div>
            <p className="eyebrow">SUPPORT WORKSPACE</p>
            <h1>
              {mode === "customer" ? "How can we help?" : "Ticket review"}
            </h1>
            <p className="muted">
              {mode === "customer"
                ? "Submit a request and follow its progress."
                : "Review AI drafts before they reach customers."}
            </p>
          </div>
          <div className="access">
            <label htmlFor="key">
              {mode === "operator" ? "Operator access key" : "Customer access key"}
            </label>
            <input
              id="key"
              type="password"
              autoComplete="off"
              value={keyInput}
              onChange={(e) => setKeyInput(e.target.value)}
              placeholder={mode === "operator" ? "Paste operator key" : "Paste customer key"}
            />
            <div className="accessActions">
              <button
                disabled={!keyInput.trim()}
                onClick={() => setKey(keyInput.trim())}
              >
                Connect
              </button>
              <button
                onClick={() => {
                  setKey("");
                  setKeyInput("");
                  setTickets([]);
                  setSelected(null);
                }}
              >
                Clear
              </button>
            </div>
          </div>
        </div>
        {error && (
          <div className="error" role="alert">
            {error}
          </div>
        )}
        {mode === "customer" && (
          <form className="submit" onSubmit={submit}>
            <label htmlFor="message">Your request</label>
            <textarea
              id="message"
              required
              minLength={3}
              maxLength={5000}
              value={message}
              onChange={(e) => setMessage(e.target.value)}
              placeholder="Tell us what happened. Include an order number if relevant."
            />
            <div className="formfoot">
              <span>Requests are reviewed by a support operator.</span>
              <button className="primary" disabled={busy || !key}>
                Submit request
              </button>
            </div>
          </form>
        )}
        <section className="workspace">
          <div className="list">
            <div className="sectionhead">
              <h2>{mode === "customer" ? "Your requests" : "All tickets"}</h2>
              <button onClick={() => void refresh()} disabled={busy || !key}>
                Refresh
              </button>
            </div>
            {mode === "operator" && (
              <div className="filters">
                <select
                  aria-label="Filter status"
                  value={status}
                  onChange={(e) => setStatus(e.target.value)}
                >
                  <option value="">All statuses</option>
                  {[
                    "pending",
                    "processing",
                    "pending_review",
                    "approved",
                    "rejected",
                    "escalated",
                    "failed",
                  ].map((x) => (
                    <option key={x}>{x}</option>
                  ))}
                </select>
                <select
                  aria-label="Filter category"
                  value={category}
                  onChange={(e) => setCategory(e.target.value)}
                >
                  <option value="">All categories</option>
                  {["refund", "delivery", "payment", "general"].map((x) => (
                    <option key={x}>{x}</option>
                  ))}
                </select>
              </div>
            )}
            {!key ? (
              <p className="empty">Enter an access key to view tickets.</p>
            ) : busy && tickets.length === 0 ? (
              <p className="empty">Loading tickets…</p>
            ) : tickets.length === 0 ? (
              <p className="empty">No tickets yet.</p>
            ) : (
              tickets.map((t) => (
                <button
                  className={
                    "ticket " + (selected?.id === t.id ? "selected" : "")
                  }
                  key={t.id}
                  onClick={() => void open(t)}
                >
                  <span className="tickettop">
                    <strong>
                      #{t.id} · {t.category}
                    </strong>
                    <span className={"badge " + t.status}>
                      {t.status.replace("_", " ")}
                    </span>
                  </span>
                  <span className="preview">{t.message}</span>
                  <small>
                    {t.customer_name ? `${t.customer_name} · ` : ""}
                    {t.created_at}
                  </small>
                </button>
              ))
            )}
          </div>
          <div className="detail">
            {!selected ? (
              <div className="placeholder">
                <div className="placeholderIcon">↗</div>
                <h2>Select a ticket</h2>
                <p>Details and responses will appear here.</p>
              </div>
            ) : (
              <>
                <div className="sectionhead">
                  <div>
                    <p className="eyebrow">TICKET #{selected.id}</p>
                    <h2>{selected.category} request</h2>
                  </div>
                  <span className={"badge " + selected.status}>
                    {selected.status.replace("_", " ")}
                  </span>
                </div>
                <div className="field">
                  <span>Customer message</span>
                  <p>{selected.message}</p>
                </div>
                {mode === "customer" ? (
                  <div className="field">
                    <span>Response</span>
                    <p>
                      {selected.approved_response ||
                        "Your request is being reviewed."}
                    </p>
                  </div>
                ) : (
                  <>
                    <div className="field">
                      <span>AI analysis</span>
                      <p>{selected.summary || "Not available"}</p>
                    </div>
                    {selected.order && (
                      <div className="field">
                        <span>Authorized order</span>
                        <p>
                          #{selected.order.id} · {selected.order.product_name} ·{" "}
                          {selected.order.status}
                        </p>
                      </div>
                    )}
                    <div className="field">
                      <span>Knowledge sources</span>
                      {selected.sources?.length ? (
                        selected.sources.map((s, i) => (
                          <div className="source" key={i}>
                            <strong>{s.title}</strong>
                            <small>
                              {s.source} · score {s.score.toFixed(2)}
                            </small>
                            <p>{s.content}</p>
                          </div>
                        ))
                      ) : (
                        <p>No matching sources.</p>
                      )}
                    </div>
                    <div className="field">
                      <label htmlFor="draft">Response draft</label>
                      <textarea
                        id="draft"
                        value={draft}
                        onChange={(e) => setDraft(e.target.value)}
                        placeholder="Write a response for the customer."
                      />
                    </div>
                    {["pending_review", "escalated", "failed"].includes(
                      selected.status,
                    ) && (
                      <div className="actions">
                        <button
                          className="primary"
                          disabled={busy || draft.trim().length < 3}
                          onClick={() => void review("approve")}
                        >
                          Approve response
                        </button>
                        <button
                          disabled={busy}
                          onClick={() => void review("reject")}
                        >
                          Reject
                        </button>
                        <button
                          disabled={busy}
                          onClick={() => void review("escalate")}
                        >
                          Escalate
                        </button>
                      </div>
                    )}
                  </>
                )}
              </>
            )}
          </div>
        </section>
      </main>
      <footer>Northstar Support · Local demo with synthetic data</footer>
    </div>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
