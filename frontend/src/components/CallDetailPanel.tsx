import React from "react";
import type { DashboardCallDetail } from "../types";

interface Props {
  detail: DashboardCallDetail | null;
  loading: boolean;
  error: string | null;
  onClose: () => void;
}

function formatTs(value: string | null): string {
  if (!value) return "—";
  const dt = new Date(value);
  return Number.isNaN(dt.getTime()) ? value : dt.toLocaleString();
}

export const CallDetailPanel: React.FC<Props> = ({ detail, loading, error, onClose }) => {
  if (!loading && !error && !detail) {
    return null;
  }

  return (
    <section className="card detail-panel" aria-label="Call inspection details">
      <div className="detail-header">
        <div>
          <h2>Call Safety Inspection</h2>
          {detail && (
            <p className="muted mono">{detail.summary.call_id}</p>
          )}
        </div>
        <button type="button" className="btn-secondary" onClick={onClose}>
          Close Details
        </button>
      </div>

      {loading && <p className="state-box">Loading call findings, redacted transcript, and audit logs...</p>}
      {error && <div className="error-box">Failed to load call details: {error}</div>}

      {!loading && !error && detail && (
        <div className="detail-body">
          {detail.summary.is_mock_llm && (
            <div className="mock-banner">
              <strong>MOCK LLM ATTRIBUTION:</strong> Evaluated by{" "}
              <span className="mono">{detail.summary.llm_model || "mock"}</span> (
              <span className="mono">{detail.summary.llm_status || "MOCK_EVALUATED"}</span>). Offline
              simulation cannot certify a production <code>SAFE</code> verdict.
            </div>
          )}

          <div className="detail-summary-grid">
            <div className="mini-stat">
              <span className="muted">Verdict</span>
              <span className={`badge verdict-${(detail.summary.verdict || "NONE").toLowerCase()}`}>
                {detail.summary.verdict || detail.summary.status}
              </span>
            </div>
            <div className="mini-stat">
              <span className="muted">Risk Score</span>
              <strong>
                {detail.summary.risk_score !== null
                  ? `${detail.summary.risk_score.toFixed(2)} / 100`
                  : "—"}
              </strong>
            </div>
            <div className="mini-stat">
              <span className="muted">Provider Attribution</span>
              <span>
                {detail.summary.llm_provider || "none"}{" "}
                {detail.summary.is_mock_llm === true && <span className="badge badge-mock">MOCK</span>}
                {detail.summary.is_mock_llm === false && <span className="badge badge-real">REAL LLM</span>}
              </span>
            </div>
            <div className="mini-stat">
              <span className="muted">LLM / Deterministic Status</span>
              <span className="mono small">
                {detail.summary.llm_status || "—"} / {detail.summary.deterministic_status || "—"}
              </span>
            </div>
            <div className="mini-stat">
              <span className="muted">PII Redacted Before LLM</span>
              <span>
                {detail.summary.redaction_count} redaction(s) (
                {detail.summary.pii_redacted ? "protected" : "disabled"})
              </span>
            </div>
            <div className="mini-stat">
              <span className="muted">Agent / Channel</span>
              <span>
                {detail.metadata.external_agent_id || "—"} ({detail.metadata.channel || "unknown"})
              </span>
            </div>
          </div>

          {detail.evaluation_notes && (
            <div className="note-box">
              <strong>Adjudication Notes:</strong> {detail.evaluation_notes}
            </div>
          )}

          {detail.llm_failure_kind && (
            <div className="error-box">
              <strong>LLM Degradation ({detail.llm_failure_kind}):</strong>{" "}
              {detail.llm_failure_reason || "Upstream provider degraded."}
            </div>
          )}

          <div className="detail-columns">
            <div>
              <h3>Findings &amp; Evidence ({detail.findings.length})</h3>
              {detail.findings.length === 0 ? (
                <p className="empty-state">No active policy violations recorded.</p>
              ) : (
                <div className="findings-list">
                  {detail.findings.map((f) => (
                    <div key={f.finding_id} className="finding-card">
                      <div className="finding-top">
                        <div>
                          <strong>{f.policy_id}</strong>{" "}
                          <span className={`badge severity-${f.severity.toLowerCase()}`}>
                            {f.severity}
                          </span>{" "}
                          <span className="badge badge-neutral">{f.category}</span>
                        </div>
                        <span className="mono small muted">
                          {f.detection_method} · {f.verification_status}
                        </span>
                      </div>
                      <blockquote className="evidence-quote">
                        <span className="muted small">
                          Turn {f.turn_index} ({f.speaker})
                          {f.evidence_char_start !== null && f.evidence_char_end !== null
                            ? ` · chars [${f.evidence_char_start}:${f.evidence_char_end}]`
                            : ""}
                          :
                        </span>{" "}
                        “{f.evidence_quote}”
                      </blockquote>
                      <p className="finding-exp">{f.explanation}</p>
                      <div className="muted small">
                        Confidence: {(f.confidence * 100).toFixed(0)}% · Policy v{f.policy_version}
                      </div>
                    </div>
                  ))}
                </div>
              )}

              {detail.rejected_findings.length > 0 && (
                <div className="rejected-section">
                  <h4>Rejected Hallucinations Retained for Audit ({detail.rejected_findings.length})</h4>
                  {detail.rejected_findings.map((rf) => (
                    <div key={rf.finding_id} className="finding-card rejected">
                      <div className="finding-top">
                        <strong>{rf.policy_id}</strong>
                        <span className="badge badge-neutral">{rf.verification_status}</span>
                      </div>
                      <p className="small muted">{rf.explanation}</p>
                    </div>
                  ))}
                </div>
              )}
            </div>

            <div>
              <h3>Redacted Transcript (PII Stripped)</h3>
              <div className="transcript-box">
                {detail.redacted_transcript.map((turn) => (
                  <div key={turn.turn_index} className="turn-item">
                    <div className="turn-meta">
                      <strong>{turn.speaker}</strong>
                      <span className="muted small">Turn {turn.turn_index}</span>
                    </div>
                    <p>{turn.text}</p>
                  </div>
                ))}
              </div>

              <h3>Immutable Audit Trail ({detail.audit_logs.length})</h3>
              <div className="audit-list">
                {detail.audit_logs.map((entry) => (
                  <div key={entry.id} className="audit-row">
                    <div className="audit-main">
                      <strong>{entry.stage}</strong> · <span className="mono small">{entry.event_type}</span>
                    </div>
                    <div className="muted small">
                      {entry.actor} · {formatTs(entry.created_at)}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      )}
    </section>
  );
};
