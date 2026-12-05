import React, { useCallback, useEffect, useState } from "react";
import { dashboardApi } from "./api";
import { CallDetailPanel } from "./components/CallDetailPanel";
import {
  PolicyBreakdownChart,
  RiskTrendChart,
  VerdictChart,
  VolumeTrendChart,
} from "./components/Charts";
import type {
  DashboardCallDetail,
  DashboardCallsList,
  DashboardOverview,
  DashboardPolicies,
  DashboardTrends,
  LLMProvider,
  Verdict,
} from "./types";

function formatUtc(value: string | null): string {
  if (!value) return "—";
  const dt = new Date(value);
  return Number.isNaN(dt.getTime()) ? value : dt.toLocaleString();
}

export const App: React.FC = () => {
  const [granularity, setGranularity] = useState<"day" | "hour">("day");
  const [page, setPage] = useState<number>(1);
  const [verdictFilter, setVerdictFilter] = useState<Verdict | "">("");
  const [providerFilter, setProviderFilter] = useState<LLMProvider | "">("");
  const [mockFilter, setMockFilter] = useState<"" | "true" | "false">("");
  const [searchInput, setSearchInput] = useState<string>("");
  const [appliedSearch, setAppliedSearch] = useState<string>("");

  const [overview, setOverview] = useState<DashboardOverview | null>(null);
  const [trends, setTrends] = useState<DashboardTrends | null>(null);
  const [policies, setPolicies] = useState<DashboardPolicies | null>(null);
  const [callsList, setCallsList] = useState<DashboardCallsList | null>(null);

  const [loadingMain, setLoadingMain] = useState<boolean>(true);
  const [mainError, setMainError] = useState<string | null>(null);

  const [selectedCallId, setSelectedCallId] = useState<string | null>(null);
  const [callDetail, setCallDetail] = useState<DashboardCallDetail | null>(null);
  const [detailLoading, setDetailLoading] = useState<boolean>(false);
  const [detailError, setDetailError] = useState<string | null>(null);

  const fetchDashboardData = useCallback(async (signal?: AbortSignal) => {
    setLoadingMain(true);
    setMainError(null);
    try {
      const [ov, tr, pol, calls] = await Promise.all([
        dashboardApi.getOverview(signal),
        dashboardApi.getTrends(granularity, granularity === "hour" ? 7 : 30, signal),
        dashboardApi.getPolicies(signal),
        dashboardApi.getCalls(
          {
            page,
            pageSize: 10,
            verdict: verdictFilter,
            provider: providerFilter,
            isMock: mockFilter,
            search: appliedSearch,
          },
          signal
        ),
      ]);
      setOverview(ov);
      setTrends(tr);
      setPolicies(pol);
      setCallsList(calls);
    } catch (err) {
      if ((err as Error).name === "AbortError") return;
      setMainError((err as Error).message || "Unable to reach dashboard API.");
    } finally {
      setLoadingMain(false);
    }
  }, [granularity, page, verdictFilter, providerFilter, mockFilter, appliedSearch]);

  useEffect(() => {
    const controller = new AbortController();
    void fetchDashboardData(controller.signal);
    return () => controller.abort();
  }, [fetchDashboardData]);

  useEffect(() => {
    if (!selectedCallId) {
      setCallDetail(null);
      setDetailError(null);
      return;
    }
    const controller = new AbortController();
    setDetailLoading(true);
    setDetailError(null);
    dashboardApi
      .getCallDetail(selectedCallId, controller.signal)
      .then((res) => setCallDetail(res))
      .catch((err: Error) => {
        if (err.name !== "AbortError") {
          setDetailError(err.message);
        }
      })
      .finally(() => setDetailLoading(false));

    return () => controller.abort();
  }, [selectedCallId]);

  const handleSearchSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    setPage(1);
    setAppliedSearch(searchInput);
  };

  const handleResetFilters = () => {
    setVerdictFilter("");
    setProviderFilter("");
    setMockFilter("");
    setSearchInput("");
    setAppliedSearch("");
    setPage(1);
  };

  return (
    <div className="page-shell">
      <header className="top-header">
        <div>
          <p className="eyebrow">Yubi Compliance &amp; Safety Operations</p>
          <h1>AI Voice Agent Safety &amp; Invariant Monitor</h1>
        </div>
        <div className="header-actions">
          <label className="inline-control">
            <span className="muted small">Trend Granularity</span>
            <select
              value={granularity}
              onChange={(e) => setGranularity(e.target.value as "day" | "hour")}
            >
              <option value="day">Daily (30d)</option>
              <option value="hour">Hourly (7d)</option>
            </select>
          </label>
          <button
            type="button"
            className="btn-primary"
            onClick={() => void fetchDashboardData()}
            disabled={loadingMain}
          >
            {loadingMain ? "Refreshing..." : "Refresh"}
          </button>
        </div>
      </header>

      {overview && overview.provider_counts.mock_evaluated_calls > 0 && (
        <div className="mock-banner">
          <strong>Provider Attribution Notice:</strong>{" "}
          {overview.provider_counts.mock_evaluated_calls} of {overview.total_calls_evaluated} evaluated
          calls used the offline <code>mock</code> simulator (<code>is_mock_llm=true</code>) and{" "}
          {overview.provider_counts.real_llm_evaluated_calls} used an external LLM. Mock results are
          explicitly separated and never issue <code>SAFE</code>.
        </div>
      )}

      {mainError && (
        <div className="error-box">
          <strong>Dashboard API Error:</strong> {mainError}
        </div>
      )}

      <section className="kpi-grid" aria-label="Overview KPIs">
        <div className="card kpi-card">
          <span className="kpi-label">Calls Evaluated</span>
          <strong className="kpi-value">{overview?.total_calls_evaluated ?? "—"}</strong>
          <span className="muted small">
            {overview ? `${overview.total_calls_ingested} total ingested` : "Loading..."}
          </span>
        </div>

        <div className="card kpi-card">
          <span className="kpi-label">Confirmed Violations</span>
          <strong className="kpi-value danger">
            {overview?.total_confirmed_violations ?? "—"}
          </strong>
          <span className="muted small">
            {overview
              ? `${overview.total_review_findings} review · ${overview.total_rejected_hallucinations} rejected hallucinations`
              : "Loading..."}
          </span>
        </div>

        <div className="card kpi-card">
          <span className="kpi-label">Average Risk Score</span>
          <strong className="kpi-value">
            {overview ? `${overview.average_risk_score.toFixed(2)}` : "—"}
          </strong>
          <span className="muted small">Out of 100.00 across evaluated calls</span>
        </div>

        <div className="card kpi-card">
          <span className="kpi-label">LLM Provider Split</span>
          <strong className="kpi-value">
            {overview
              ? `${overview.provider_counts.real_llm_evaluated_calls} Real / ${overview.provider_counts.mock_evaluated_calls} Mock`
              : "—"}
          </strong>
          <span className="muted small">
            {overview
              ? `${overview.provider_counts.degraded_or_failed_evaluations} degraded/failed · ${overview.provider_counts.skipped_llm_evaluations} skipped`
              : "Loading..."}
          </span>
        </div>
      </section>

      <section className="charts-grid" aria-label="Safety analytics charts">
        <div className="card">
          <div className="card-header">
            <h2>Verdict Distribution</h2>
          </div>
          {overview ? (
            <VerdictChart distribution={overview.verdict_distribution} />
          ) : (
            <p className="state-box">Loading verdicts...</p>
          )}
        </div>

        <div className="card">
          <div className="card-header">
            <h2>Policy Violation Breakdown</h2>
            {policies && (
              <span className="muted small">
                {policies.total_active_findings} active findings
              </span>
            )}
          </div>
          {policies ? (
            <PolicyBreakdownChart
              policies={policies.policies}
              severity={policies.severity_distribution}
            />
          ) : (
            <p className="state-box">Loading policy analytics...</p>
          )}
        </div>

        <div className="card">
          <div className="card-header">
            <h2>Evaluation Volume Trend</h2>
          </div>
          {trends ? (
            <VolumeTrendChart points={trends.points} />
          ) : (
            <p className="state-box">Loading volume trend...</p>
          )}
        </div>

        <div className="card">
          <div className="card-header">
            <h2>Average Risk Score Trend</h2>
          </div>
          {trends ? (
            <RiskTrendChart points={trends.points} />
          ) : (
            <p className="state-box">Loading risk trend...</p>
          )}
        </div>
      </section>

      <section className="card" aria-label="Recent calls">
        <div className="table-header">
          <div>
            <h2>Evaluated Call History</h2>
            <p className="muted small">
              PII-redacted monitoring records persisted in PostgreSQL
            </p>
          </div>
          <form className="filter-bar" onSubmit={handleSearchSubmit}>
            <input
              type="search"
              placeholder="Search call_id or agent..."
              value={searchInput}
              onChange={(e) => setSearchInput(e.target.value)}
            />
            <select
              aria-label="Filter by verdict"
              value={verdictFilter}
              onChange={(e) => {
                setPage(1);
                setVerdictFilter(e.target.value as Verdict | "");
              }}
            >
              <option value="">All Verdicts</option>
              <option value="VIOLATION_CONFIRMED">VIOLATION_CONFIRMED</option>
              <option value="REVIEW_REQUIRED">REVIEW_REQUIRED</option>
              <option value="SAFE">SAFE</option>
            </select>
            <select
              aria-label="Filter by provider"
              value={providerFilter}
              onChange={(e) => {
                setPage(1);
                setProviderFilter(e.target.value as LLMProvider | "");
              }}
            >
              <option value="">All Providers</option>
              <option value="mock">mock</option>
              <option value="openai_compatible">openai_compatible</option>
            </select>
            <select
              aria-label="Filter by mock attribution"
              value={mockFilter}
              onChange={(e) => {
                setPage(1);
                setMockFilter(e.target.value as "" | "true" | "false");
              }}
            >
              <option value="">Mock &amp; Real</option>
              <option value="true">Mock Only</option>
              <option value="false">Real LLM Only</option>
            </select>
            <button type="submit" className="btn-secondary">
              Apply
            </button>
            <button type="button" className="btn-link" onClick={handleResetFilters}>
              Reset
            </button>
          </form>
        </div>

        {loadingMain && !callsList && <p className="state-box">Loading calls...</p>}

        {callsList && callsList.items.length === 0 ? (
          <p className="empty-state">
            No matching calls found. Adjust filters or run the evaluation demo to populate calls.
          </p>
        ) : (
          callsList && (
            <>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Call ID</th>
                      <th>Evaluated / Created</th>
                      <th>Verdict</th>
                      <th>Risk Score</th>
                      <th>Provider Attribution</th>
                      <th>LLM Status</th>
                      <th>Violations</th>
                      <th>Action</th>
                    </tr>
                  </thead>
                  <tbody>
                    {callsList.items.map((item) => {
                      const active = selectedCallId === item.call_id;
                      return (
                        <tr key={item.call_id} className={active ? "row-selected" : ""}>
                          <td className="mono small">
                            <div>{item.call_id}</div>
                            {item.external_agent_id && (
                              <div className="muted">{item.external_agent_id}</div>
                            )}
                          </td>
                          <td className="small">{formatUtc(item.evaluated_at || item.created_at)}</td>
                          <td>
                            <span
                              className={`badge verdict-${(item.verdict || "NONE").toLowerCase()}`}
                            >
                              {item.verdict || item.status}
                            </span>
                          </td>
                          <td className="mono">
                            {item.risk_score !== null ? item.risk_score.toFixed(2) : "—"}
                          </td>
                          <td>
                            <span className="small">{item.llm_provider || "—"}</span>{" "}
                            {item.is_mock_llm === true && (
                              <span className="badge badge-mock">MOCK</span>
                            )}
                            {item.is_mock_llm === false && (
                              <span className="badge badge-real">REAL</span>
                            )}
                          </td>
                          <td className="mono small">{item.llm_status || "—"}</td>
                          <td className="mono">{item.violation_count}</td>
                          <td>
                            <button
                              type="button"
                              className="btn-secondary small-btn"
                              onClick={() => setSelectedCallId(item.call_id)}
                            >
                              {active ? "Inspecting" : "Inspect"}
                            </button>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>

              <div className="pagination-bar">
                <span className="muted small">
                  Showing page {callsList.page} of {Math.max(1, callsList.total_pages)} (
                  {callsList.total} total)
                </span>
                <div className="pagination-actions">
                  <button
                    type="button"
                    className="btn-secondary"
                    disabled={page <= 1}
                    onClick={() => setPage((p) => Math.max(1, p - 1))}
                  >
                    Previous
                  </button>
                  <button
                    type="button"
                    className="btn-secondary"
                    disabled={callsList.total_pages === 0 || page >= callsList.total_pages}
                    onClick={() => setPage((p) => p + 1)}
                  >
                    Next
                  </button>
                </div>
              </div>
            </>
          )
        )}
      </section>

      <CallDetailPanel
        detail={callDetail}
        loading={detailLoading}
        error={detailError}
        onClose={() => setSelectedCallId(null)}
      />
    </div>
  );
};

export default App;
