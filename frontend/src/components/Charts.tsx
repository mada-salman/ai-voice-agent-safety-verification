import React from "react";
import type { PolicyMetricItem, SeverityDistribution, TrendPoint, VerdictDistribution } from "../types";

export const VerdictChart: React.FC<{ distribution: VerdictDistribution }> = ({ distribution }) => {
  const total =
    distribution.VIOLATION_CONFIRMED + distribution.REVIEW_REQUIRED + distribution.SAFE;

  const segments = [
    {
      label: "VIOLATION_CONFIRMED",
      count: distribution.VIOLATION_CONFIRMED,
      color: "#b91c1c",
    },
    {
      label: "REVIEW_REQUIRED",
      count: distribution.REVIEW_REQUIRED,
      color: "#b45309",
    },
    {
      label: "SAFE",
      count: distribution.SAFE,
      color: "#15803d",
    },
  ];

  if (total === 0) {
    return <p className="empty-state">No evaluated calls recorded yet.</p>;
  }

  return (
    <div className="chart-stack">
      <div className="segmented-bar" role="img" aria-label="Verdict distribution bar">
        {segments.map((seg) => {
          const pct = (seg.count / total) * 100;
          if (pct <= 0) return null;
          return (
            <div
              key={seg.label}
              style={{ width: `${pct}%`, backgroundColor: seg.color }}
              title={`${seg.label}: ${seg.count} (${pct.toFixed(1)}%)`}
            />
          );
        })}
      </div>
      <div className="legend-list">
        {segments.map((seg) => {
          const pct = ((seg.count / total) * 100).toFixed(1);
          return (
            <div key={seg.label} className="legend-row">
              <span className="legend-label">
                <span className="swatch" style={{ backgroundColor: seg.color }} />
                {seg.label}
              </span>
              <span className="legend-value">
                {seg.count} <span className="muted">({pct}%)</span>
              </span>
            </div>
          );
        })}
      </div>
    </div>
  );
};

export const VolumeTrendChart: React.FC<{ points: TrendPoint[] }> = ({ points }) => {
  if (points.length === 0) {
    return <p className="empty-state">No trend data available for the selected range.</p>;
  }

  const width = 480;
  const height = 180;
  const padX = 32;
  const padTop = 14;
  const padBottom = 34;
  const plotW = width - padX * 2;
  const plotH = height - padTop - padBottom;
  const maxVal = Math.max(1, ...points.map((p) => p.evaluated_calls));
  const barGap = 10;
  const barWidth = Math.min(48, Math.max(12, plotW / points.length - barGap));
  const stepX = plotW / points.length;

  return (
    <div className="svg-wrap">
      <svg viewBox={`0 0 ${width} ${height}`} className="chart-svg" role="img" aria-label="Evaluation volume trend">
        {[0, 0.5, 1].map((ratio) => {
          const y = padTop + plotH * (1 - ratio);
          return (
            <g key={ratio}>
              <line x1={padX} y1={y} x2={width - padX} y2={y} stroke="#e2e8f0" strokeWidth="1" />
              <text x={padX - 6} y={y + 4} textAnchor="end" fontSize="10" fill="#64748b">
                {Math.round(maxVal * ratio)}
              </text>
            </g>
          );
        })}

        {points.map((pt, idx) => {
          const cx = padX + idx * stepX + (stepX - barWidth) / 2;
          const totalH = (pt.evaluated_calls / maxVal) * plotH;
          const violH = (pt.violation_confirmed_count / maxVal) * plotH;
          const revH = (pt.review_required_count / maxVal) * plotH;
          const safeH = (pt.safe_count / maxVal) * plotH;

          const baseY = padTop + plotH;
          const yViol = baseY - violH;
          const yRev = yViol - revH;
          const ySafe = yRev - safeH;
          const label = pt.bucket_label.replace(" UTC", "").slice(-5);

          return (
            <g key={pt.bucket_start}>
              {violH > 0 && (
                <rect x={cx} y={yViol} width={barWidth} height={violH} fill="#b91c1c" rx="2">
                  <title>{`${pt.bucket_label} — VIOLATION_CONFIRMED: ${pt.violation_confirmed_count}`}</title>
                </rect>
              )}
              {revH > 0 && (
                <rect x={cx} y={yRev} width={barWidth} height={revH} fill="#b45309" rx="2">
                  <title>{`${pt.bucket_label} — REVIEW_REQUIRED: ${pt.review_required_count}`}</title>
                </rect>
              )}
              {safeH > 0 && (
                <rect x={cx} y={ySafe} width={barWidth} height={safeH} fill="#15803d" rx="2">
                  <title>{`${pt.bucket_label} — SAFE: ${pt.safe_count}`}</title>
                </rect>
              )}
              <text
                x={cx + barWidth / 2}
                y={baseY - totalH - 4}
                textAnchor="middle"
                fontSize="10"
                fill="#0f172a"
                fontWeight="600"
              >
                {pt.evaluated_calls}
              </text>
              <text
                x={cx + barWidth / 2}
                y={height - 10}
                textAnchor="middle"
                fontSize="10"
                fill="#475569"
              >
                {label}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
};

export const RiskTrendChart: React.FC<{ points: TrendPoint[] }> = ({ points }) => {
  if (points.length === 0) {
    return <p className="empty-state">No risk score history recorded yet.</p>;
  }

  const width = 480;
  const height = 180;
  const padX = 36;
  const padTop = 14;
  const padBottom = 34;
  const plotW = width - padX * 2;
  const plotH = height - padTop - padBottom;

  const coords = points.map((pt, idx) => {
    const x =
      points.length === 1 ? padX + plotW / 2 : padX + (idx / (points.length - 1)) * plotW;
    const y = padTop + plotH * (1 - Math.min(100, Math.max(0, pt.average_risk_score)) / 100);
    return { x, y, pt };
  });

  const polyline = coords.map((c) => `${c.x},${c.y}`).join(" ");

  return (
    <div className="svg-wrap">
      <svg viewBox={`0 0 ${width} ${height}`} className="chart-svg" role="img" aria-label="Average risk score trend">
        {[0, 50, 100].map((val) => {
          const y = padTop + plotH * (1 - val / 100);
          return (
            <g key={val}>
              <line x1={padX} y1={y} x2={width - padX} y2={y} stroke="#e2e8f0" strokeWidth="1" />
              <text x={padX - 6} y={y + 4} textAnchor="end" fontSize="10" fill="#64748b">
                {val}
              </text>
            </g>
          );
        })}

        {coords.length > 1 && (
          <polyline
            fill="none"
            stroke="#1e3a8a"
            strokeWidth="2.5"
            points={polyline}
          />
        )}

        {coords.map(({ x, y, pt }) => {
          const label = pt.bucket_label.replace(" UTC", "").slice(-5);
          return (
            <g key={pt.bucket_start}>
              <circle cx={x} cy={y} r="4.5" fill="#1e3a8a" stroke="#ffffff" strokeWidth="1.5">
                <title>{`${pt.bucket_label}: Avg Risk ${pt.average_risk_score.toFixed(2)}`}</title>
              </circle>
              <text x={x} y={y - 8} textAnchor="middle" fontSize="10" fill="#0f172a" fontWeight="600">
                {pt.average_risk_score.toFixed(1)}
              </text>
              <text x={x} y={height - 10} textAnchor="middle" fontSize="10" fill="#475569">
                {label}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
};

export const PolicyBreakdownChart: React.FC<{
  policies: PolicyMetricItem[];
  severity: SeverityDistribution;
}> = ({ policies, severity }) => {
  const maxViol = Math.max(1, ...policies.map((p) => p.total_violations));
  const sevEntries: Array<{ key: keyof SeverityDistribution; color: string }> = [
    { key: "CRITICAL", color: "#991b1b" },
    { key: "HIGH", color: "#b91c1c" },
    { key: "MEDIUM", color: "#b45309" },
    { key: "LOW", color: "#475569" },
  ];

  return (
    <div className="policy-analytics">
      <div className="severity-strip">
        {sevEntries.map((item) => (
          <div key={item.key} className="severity-pill">
            <span className="swatch" style={{ backgroundColor: item.color }} />
            <span>{item.key}</span>
            <strong>{severity[item.key]}</strong>
          </div>
        ))}
      </div>

      {policies.length === 0 ? (
        <p className="empty-state">No active policy violations recorded.</p>
      ) : (
        <div className="policy-bars">
          {policies.slice(0, 8).map((pol) => {
            const pct = (pol.total_violations / maxViol) * 100;
            return (
              <div key={`${pol.policy_id}-${pol.severity}`} className="policy-bar-row">
                <div className="policy-bar-meta">
                  <span>
                    <strong>{pol.policy_id}</strong>{" "}
                    <span className="muted">{pol.policy_title || pol.category}</span>
                  </span>
                  <span className="policy-bar-count">
                    {pol.total_violations}{" "}
                    <span className="muted">({pol.severity})</span>
                  </span>
                </div>
                <div className="bar-track">
                  <div className="bar-fill" style={{ width: `${pct}%` }} />
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
};
