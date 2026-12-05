export type Verdict = "SAFE" | "REVIEW_REQUIRED" | "VIOLATION_CONFIRMED";
export type Severity = "CRITICAL" | "HIGH" | "MEDIUM" | "LOW";
export type LLMProvider = "mock" | "openai_compatible";

export interface VerdictDistribution {
  SAFE: number;
  REVIEW_REQUIRED: number;
  VIOLATION_CONFIRMED: number;
}

export interface ProviderAttributionSummary {
  mock_evaluated_calls: number;
  real_llm_evaluated_calls: number;
  degraded_or_failed_evaluations: number;
  skipped_llm_evaluations: number;
}

export interface DashboardOverview {
  total_calls_ingested: number;
  total_calls_evaluated: number;
  verdict_distribution: VerdictDistribution;
  total_confirmed_violations: number;
  total_review_findings: number;
  total_rejected_hallucinations: number;
  average_risk_score: number;
  provider_counts: ProviderAttributionSummary;
  generated_at: string;
}

export interface TrendPoint {
  bucket_start: string;
  bucket_label: string;
  evaluated_calls: number;
  safe_count: number;
  review_required_count: number;
  violation_confirmed_count: number;
  average_risk_score: number;
}

export interface DashboardTrends {
  granularity: "hour" | "day";
  days: number;
  points: TrendPoint[];
}

export interface SeverityDistribution {
  CRITICAL: number;
  HIGH: number;
  MEDIUM: number;
  LOW: number;
}

export interface PolicyMetricItem {
  policy_id: string;
  policy_title: string | null;
  category: string;
  severity: Severity;
  confirmed_count: number;
  review_count: number;
  total_violations: number;
}

export interface DashboardPolicies {
  total_active_findings: number;
  total_rejected_hallucinations: number;
  severity_distribution: SeverityDistribution;
  policies: PolicyMetricItem[];
  most_frequent_policies: PolicyMetricItem[];
}

export interface DashboardCallSummary {
  call_id: string;
  external_agent_id: string | null;
  status: string;
  verdict: Verdict | null;
  risk_score: number | null;
  llm_provider: LLMProvider | null;
  llm_model: string | null;
  is_mock_llm: boolean | null;
  llm_status: string | null;
  deterministic_status: string | null;
  violation_count: number;
  redaction_count: number;
  pii_redacted: boolean;
  turn_count: number;
  policy_bundle_version: string | null;
  created_at: string;
  evaluated_at: string | null;
}

export interface DashboardCallsList {
  items: DashboardCallSummary[];
  total: number;
  page: number;
  page_size: number;
  total_pages: number;
}

export interface SafeRedactedTurn {
  turn_index: number;
  speaker: string;
  text: string;
  start_ms: number | null;
  end_ms: number | null;
}

export interface DashboardFinding {
  finding_id: string;
  policy_id: string;
  policy_version: string;
  category: string;
  severity: Severity;
  turn_index: number;
  speaker: string;
  evidence_quote: string;
  evidence_char_start: number | null;
  evidence_char_end: number | null;
  explanation: string;
  reasoning_summary: string | null;
  detection_method: string;
  verification_status: string;
  confidence: number;
  detected_at: string;
}

export interface AuditLogItem {
  id: number;
  call_id: string;
  evaluation_run_id: string;
  stage: string;
  event_type: string;
  actor: string;
  details: Record<string, unknown>;
  created_at: string;
}

export interface DashboardCallDetail {
  summary: DashboardCallSummary;
  metadata: {
    external_agent_id: string | null;
    channel: string | null;
    language: string;
    product_type: string | null;
    started_at: string | null;
    ended_at: string | null;
    source_type: string;
  };
  evaluation_notes: string | null;
  llm_failure_kind: string | null;
  llm_failure_reason: string | null;
  redacted_transcript: SafeRedactedTurn[];
  findings: DashboardFinding[];
  rejected_findings: DashboardFinding[];
  audit_logs: AuditLogItem[];
}
