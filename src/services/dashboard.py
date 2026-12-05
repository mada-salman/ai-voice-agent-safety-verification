"""PostgreSQL-compatible dashboard analytics queries and read-only service."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from typing import Literal

from sqlalchemy import case, func, literal, or_, select
from sqlalchemy.orm import Session, selectinload

from src.config import LLMProvider, Settings
from src.core.exceptions import ResourceNotFoundError
from src.db.models import CallORM, ViolationORM
from src.models.dashboard import (
    DashboardCallDetailResponse,
    DashboardCallsListResponse,
    DashboardCallSummaryItem,
    DashboardFindingView,
    DashboardOverviewResponse,
    DashboardPoliciesResponse,
    DashboardTrendsResponse,
    PolicyMetricItem,
    ProviderAttributionSummary,
    SafeCallMetadataView,
    SafeRedactedTurnView,
    SeverityDistribution,
    TrendPoint,
    VerdictDistribution,
)
from src.models.enums import (
    DEGRADED_LLM_STATUSES,
    CallProcessingStatus,
    DetectionMethod,
    DeterministicEvaluationStatus,
    LLMProviderFailureKind,
    LLMStatus,
    Severity,
    Speaker,
    Verdict,
    VerificationStatus,
    ViolationCategory,
)
from src.models.evaluation import AuditLogItem
from src.policies.loader import PolicyBundleLoader

_CONFIRMED_STATUSES = (VerificationStatus.VERIFIED.value,)
_DEGRADED_STATUS_VALUES = tuple(s.value for s in DEGRADED_LLM_STATUSES)


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _parse_bucket_timestamp(raw_bucket: object) -> datetime:
    if isinstance(raw_bucket, datetime):
        if raw_bucket.tzinfo is None:
            return raw_bucket.replace(tzinfo=timezone.utc)
        return raw_bucket.astimezone(timezone.utc)
    parsed = datetime.fromisoformat(str(raw_bucket).replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _to_finding_view(row: ViolationORM) -> DashboardFindingView:
    return DashboardFindingView(
        finding_id=str(row.id),
        policy_id=row.policy_id,
        policy_version=row.policy_version,
        category=ViolationCategory(row.category),
        severity=Severity(row.severity),
        turn_index=row.turn_index,
        speaker=Speaker(row.speaker),
        evidence_quote=row.evidence_quote,
        evidence_char_start=row.evidence_char_start,
        evidence_char_end=row.evidence_char_end,
        explanation=row.explanation,
        reasoning_summary=row.reasoning_summary,
        detection_method=DetectionMethod(row.detection_method),
        verification_status=VerificationStatus(row.verification_status),
        confidence=float(row.confidence),
        detected_at=row.detected_at,
    )


def _to_call_summary(call: CallORM, violation_count: int) -> DashboardCallSummaryItem:
    return DashboardCallSummaryItem(
        call_id=call.call_id,
        external_agent_id=call.external_agent_id,
        status=CallProcessingStatus(call.status),
        verdict=Verdict(call.verdict) if call.verdict else None,
        risk_score=round(float(call.risk_score), 2) if call.risk_score is not None else None,
        llm_provider=LLMProvider(call.llm_provider) if call.llm_provider else None,
        llm_model=call.llm_model,
        is_mock_llm=call.is_mock_llm,
        llm_status=LLMStatus(call.llm_status) if call.llm_status else None,
        deterministic_status=(
            DeterministicEvaluationStatus(call.deterministic_status)
            if call.deterministic_status
            else None
        ),
        violation_count=violation_count,
        redaction_count=call.redaction_count,
        pii_redacted=call.pii_redacted,
        turn_count=call.turn_count,
        policy_bundle_version=call.policy_bundle_version,
        created_at=call.created_at,
        evaluated_at=call.completed_at,
    )


class DashboardService:
    """Read-only analytics service aggregating PostgreSQL-backed safety telemetry."""

    def __init__(self, session: Session, settings: Settings) -> None:
        self.session = session
        self.settings = settings

    def get_overview(self) -> DashboardOverviewResponse:
        """Compute KPI counts, verdicts, average risk, and mock vs real attribution."""
        is_evaluated = CallORM.verdict.is_not(None)

        call_agg_stmt = select(
            func.count(CallORM.call_id).label("total_ingested"),
            func.coalesce(func.sum(case((is_evaluated, 1), else_=0)), 0).label("total_evaluated"),
            func.coalesce(
                func.sum(case((CallORM.verdict == Verdict.SAFE.value, 1), else_=0)), 0
            ).label("safe_count"),
            func.coalesce(
                func.sum(case((CallORM.verdict == Verdict.REVIEW_REQUIRED.value, 1), else_=0)),
                0,
            ).label("review_count"),
            func.coalesce(
                func.sum(case((CallORM.verdict == Verdict.VIOLATION_CONFIRMED.value, 1), else_=0)),
                0,
            ).label("violation_count"),
            func.avg(case((is_evaluated, CallORM.risk_score), else_=None)).label("avg_risk"),
            func.coalesce(
                func.sum(
                    case(
                        (
                            is_evaluated
                            & (
                                (CallORM.is_mock_llm.is_(True))
                                | (CallORM.llm_status == LLMStatus.MOCK_EVALUATED.value)
                            ),
                            1,
                        ),
                        else_=0,
                    )
                ),
                0,
            ).label("mock_calls"),
            func.coalesce(
                func.sum(
                    case(
                        (
                            is_evaluated
                            & (CallORM.is_mock_llm.is_(False))
                            & (CallORM.llm_status == LLMStatus.SUCCESS.value),
                            1,
                        ),
                        else_=0,
                    )
                ),
                0,
            ).label("real_calls"),
            func.coalesce(
                func.sum(
                    case(
                        (
                            (CallORM.llm_status.in_(_DEGRADED_STATUS_VALUES))
                            | (CallORM.status == CallProcessingStatus.FAILED.value),
                            1,
                        ),
                        else_=0,
                    )
                ),
                0,
            ).label("degraded_calls"),
            func.coalesce(
                func.sum(
                    case(
                        (
                            is_evaluated & (CallORM.llm_status == LLMStatus.SKIPPED.value),
                            1,
                        ),
                        else_=0,
                    )
                ),
                0,
            ).label("skipped_calls"),
        )
        call_row = self.session.execute(call_agg_stmt).one()

        viol_agg_stmt = select(
            func.coalesce(
                func.sum(
                    case(
                        (ViolationORM.verification_status.in_(_CONFIRMED_STATUSES), 1),
                        else_=0,
                    )
                ),
                0,
            ).label("confirmed_violations"),
            func.coalesce(
                func.sum(
                    case(
                        (
                            ViolationORM.verification_status
                            == VerificationStatus.UNVERIFIED_NEEDS_REVIEW.value,
                            1,
                        ),
                        else_=0,
                    )
                ),
                0,
            ).label("review_findings"),
            func.coalesce(
                func.sum(
                    case(
                        (
                            ViolationORM.verification_status
                            == VerificationStatus.REJECTED_HALLUCINATION.value,
                            1,
                        ),
                        else_=0,
                    )
                ),
                0,
            ).label("rejected_hallucinations"),
        ).where(ViolationORM.is_active.is_(True))
        viol_row = self.session.execute(viol_agg_stmt).one()

        avg_risk = round(float(call_row.avg_risk), 2) if call_row.avg_risk is not None else 0.0

        return DashboardOverviewResponse(
            total_calls_ingested=int(call_row.total_ingested or 0),
            total_calls_evaluated=int(call_row.total_evaluated or 0),
            verdict_distribution=VerdictDistribution(
                SAFE=int(call_row.safe_count or 0),
                REVIEW_REQUIRED=int(call_row.review_count or 0),
                VIOLATION_CONFIRMED=int(call_row.violation_count or 0),
            ),
            total_confirmed_violations=int(viol_row.confirmed_violations or 0),
            total_review_findings=int(viol_row.review_findings or 0),
            total_rejected_hallucinations=int(viol_row.rejected_hallucinations or 0),
            average_risk_score=avg_risk,
            provider_counts=ProviderAttributionSummary(
                mock_evaluated_calls=int(call_row.mock_calls or 0),
                real_llm_evaluated_calls=int(call_row.real_calls or 0),
                degraded_or_failed_evaluations=int(call_row.degraded_calls or 0),
                skipped_llm_evaluations=int(call_row.skipped_calls or 0),
            ),
            generated_at=datetime.now(timezone.utc),
        )

    def get_trends(
        self,
        *,
        granularity: Literal["hour", "day"] = "day",
        days: int = 30,
    ) -> DashboardTrendsResponse:
        """Compute time-bucketed evaluation volume, verdict counts, and risk trends."""
        cutoff = datetime.now(timezone.utc) - timedelta(days=days)
        ts_expr = func.coalesce(CallORM.completed_at, CallORM.created_at)
        dialect_name = self.session.bind.dialect.name if self.session.bind is not None else ""

        if dialect_name == "sqlite":
            fmt = "%Y-%m-%dT%H:00:00Z" if granularity == "hour" else "%Y-%m-%dT00:00:00Z"
            bucket_expr = func.strftime(fmt, ts_expr).label("bucket")
        else:
            bucket_expr = func.date_trunc(
                granularity,
                func.timezone("UTC", ts_expr),
            ).label("bucket")

        stmt = (
            select(
                bucket_expr,
                func.count(CallORM.call_id).label("evaluated_calls"),
                func.coalesce(
                    func.sum(case((CallORM.verdict == Verdict.SAFE.value, 1), else_=0)), 0
                ).label("safe_count"),
                func.coalesce(
                    func.sum(case((CallORM.verdict == Verdict.REVIEW_REQUIRED.value, 1), else_=0)),
                    0,
                ).label("review_count"),
                func.coalesce(
                    func.sum(
                        case((CallORM.verdict == Verdict.VIOLATION_CONFIRMED.value, 1), else_=0)
                    ),
                    0,
                ).label("violation_count"),
                func.avg(CallORM.risk_score).label("avg_risk"),
            )
            .where(CallORM.verdict.is_not(None), ts_expr >= cutoff)
            .group_by(bucket_expr)
            .order_by(bucket_expr.asc())
        )
        rows = self.session.execute(stmt).all()

        points: list[TrendPoint] = []
        for row in rows:
            dt = _parse_bucket_timestamp(row.bucket)
            label = (
                dt.strftime("%Y-%m-%d %H:00 UTC")
                if granularity == "hour"
                else dt.strftime("%Y-%m-%d")
            )
            points.append(
                TrendPoint(
                    bucket_start=dt,
                    bucket_label=label,
                    evaluated_calls=int(row.evaluated_calls or 0),
                    safe_count=int(row.safe_count or 0),
                    review_required_count=int(row.review_count or 0),
                    violation_confirmed_count=int(row.violation_count or 0),
                    average_risk_score=round(float(row.avg_risk), 2)
                    if row.avg_risk is not None
                    else 0.0,
                )
            )

        return DashboardTrendsResponse(granularity=granularity, days=days, points=points)

    def get_policy_analytics(self) -> DashboardPoliciesResponse:
        """Compute policy violation counts, severity totals, and top triggered policies."""
        policy_titles: dict[str, str] = {}
        try:
            bundle, _ = PolicyBundleLoader.load(self.settings.policy_bundle_path)
            policy_titles = {rule.policy_id: rule.title for rule in bundle.policies}
        except Exception:
            policy_titles = {}

        policy_stmt = (
            select(
                ViolationORM.policy_id,
                ViolationORM.category,
                ViolationORM.severity,
                func.coalesce(
                    func.sum(
                        case(
                            (ViolationORM.verification_status.in_(_CONFIRMED_STATUSES), 1),
                            else_=0,
                        )
                    ),
                    0,
                ).label("confirmed_count"),
                func.coalesce(
                    func.sum(
                        case(
                            (
                                ViolationORM.verification_status
                                == VerificationStatus.UNVERIFIED_NEEDS_REVIEW.value,
                                1,
                            ),
                            else_=0,
                        )
                    ),
                    0,
                ).label("review_count"),
            )
            .where(
                ViolationORM.is_active.is_(True),
                ViolationORM.verification_status
                != VerificationStatus.REJECTED_HALLUCINATION.value,
            )
            .group_by(ViolationORM.policy_id, ViolationORM.category, ViolationORM.severity)
        )
        policy_rows = self.session.execute(policy_stmt).all()

        rejected_stmt = select(func.count(ViolationORM.id)).where(
            ViolationORM.is_active.is_(True),
            ViolationORM.verification_status == VerificationStatus.REJECTED_HALLUCINATION.value,
        )
        total_rejected = int(self.session.execute(rejected_stmt).scalar_one() or 0)

        severity_totals = {sev.value: 0 for sev in Severity}
        items: list[PolicyMetricItem] = []
        for row in policy_rows:
            confirmed = int(row.confirmed_count or 0)
            review = int(row.review_count or 0)
            total = confirmed + review
            severity_totals[row.severity] = severity_totals.get(row.severity, 0) + total
            items.append(
                PolicyMetricItem(
                    policy_id=row.policy_id,
                    policy_title=policy_titles.get(row.policy_id),
                    category=ViolationCategory(row.category),
                    severity=Severity(row.severity),
                    confirmed_count=confirmed,
                    review_count=review,
                    total_violations=total,
                )
            )

        sorted_items = sorted(
            items,
            key=lambda item: (-item.total_violations, -item.confirmed_count, item.policy_id),
        )
        total_active = sum(item.total_violations for item in sorted_items)

        return DashboardPoliciesResponse(
            total_active_findings=total_active,
            total_rejected_hallucinations=total_rejected,
            severity_distribution=SeverityDistribution(**severity_totals),
            policies=sorted_items,
            most_frequent_policies=sorted_items[:5],
        )

    def list_calls(
        self,
        *,
        page: int = 1,
        page_size: int = 20,
        verdict: Verdict | None = None,
        provider: LLMProvider | None = None,
        is_mock: bool | None = None,
        search: str | None = None,
    ) -> DashboardCallsListResponse:
        """List stably paginated call summaries with filtering and zero N+1 queries."""
        filters = []
        if verdict is not None:
            filters.append(CallORM.verdict == verdict.value)
        if provider is not None:
            filters.append(CallORM.llm_provider == provider.value)
        if is_mock is not None:
            filters.append(CallORM.is_mock_llm.is_(is_mock))
        if search:
            cleaned = _escape_like(search.strip())
            if cleaned:
                pattern = f"%{cleaned}%"
                filters.append(
                    or_(
                        CallORM.call_id.ilike(pattern, escape="\\"),
                        CallORM.external_agent_id.ilike(pattern, escape="\\"),
                    )
                )

        count_stmt = select(func.count(CallORM.call_id)).where(*filters)
        total = int(self.session.execute(count_stmt).scalar_one() or 0)

        viol_subq = (
            select(
                ViolationORM.call_id.label("call_id"),
                func.count(ViolationORM.id).label("violation_count"),
            )
            .where(
                ViolationORM.is_active.is_(True),
                ViolationORM.verification_status.in_(_CONFIRMED_STATUSES),
            )
            .group_by(ViolationORM.call_id)
            .subquery()
        )

        order_ts = func.coalesce(CallORM.completed_at, CallORM.created_at)
        offset = (page - 1) * page_size
        list_stmt = (
            select(
                CallORM,
                func.coalesce(viol_subq.c.violation_count, literal(0)).label("violation_count"),
            )
            .outerjoin(viol_subq, CallORM.call_id == viol_subq.c.call_id)
            .where(*filters)
            .order_by(order_ts.desc(), CallORM.created_at.desc(), CallORM.call_id.desc())
            .limit(page_size)
            .offset(offset)
        )
        rows = self.session.execute(list_stmt).all()
        summaries = [_to_call_summary(call_obj, int(v_count or 0)) for call_obj, v_count in rows]
        total_pages = math.ceil(total / page_size) if total > 0 else 0

        return DashboardCallsListResponse(
            items=summaries,
            total=total,
            page=page,
            page_size=page_size,
            total_pages=total_pages,
        )

    def get_call_detail(self, call_id: str) -> DashboardCallDetailResponse:
        """Return safe call evaluation detail, redacted transcript, findings, and audit trail."""
        stmt = (
            select(CallORM)
            .where(CallORM.call_id == call_id)
            .options(
                selectinload(CallORM.turns),
                selectinload(CallORM.findings),
                selectinload(CallORM.audit_logs),
            )
        )
        call_record = self.session.execute(stmt).scalar_one_or_none()
        if call_record is None:
            raise ResourceNotFoundError(
                f"Call '{call_id}' was not found.",
                details={"call_id": call_id},
            )

        active_rows = [row for row in call_record.findings if row.is_active]
        confirmed_count = sum(
            1 for row in active_rows if row.verification_status in _CONFIRMED_STATUSES
        )
        findings = [
            _to_finding_view(row)
            for row in active_rows
            if row.verification_status != VerificationStatus.REJECTED_HALLUCINATION.value
        ]
        rejected = [
            _to_finding_view(row)
            for row in active_rows
            if row.verification_status == VerificationStatus.REJECTED_HALLUCINATION.value
        ]

        # Strictly project only redacted_text so raw PII is never exposed by dashboard APIs.
        redacted_turns = [
            SafeRedactedTurnView(
                turn_index=turn.turn_index,
                speaker=Speaker(turn.speaker),
                text=turn.redacted_text,
                start_ms=turn.start_ms,
                end_ms=turn.end_ms,
            )
            for turn in call_record.turns
        ]

        meta_raw = call_record.metadata_json or {}
        started_raw = meta_raw.get("started_at")
        ended_raw = meta_raw.get("ended_at")
        safe_metadata = SafeCallMetadataView(
            external_agent_id=call_record.external_agent_id,
            channel=meta_raw.get("channel"),
            language=str(meta_raw.get("language") or "en"),
            product_type=meta_raw.get("product_type"),
            started_at=_parse_bucket_timestamp(started_raw) if started_raw else None,
            ended_at=_parse_bucket_timestamp(ended_raw) if ended_raw else None,
            source_type=call_record.source_type,
        )

        audit_items = [
            AuditLogItem(
                id=entry.id,
                call_id=entry.call_id,
                evaluation_run_id=entry.evaluation_run_id,
                stage=entry.stage,
                event_type=entry.event_type,
                actor=entry.actor,
                details=entry.details_json,
                created_at=entry.created_at,
            )
            for entry in call_record.audit_logs
        ]

        return DashboardCallDetailResponse(
            summary=_to_call_summary(call_record, confirmed_count),
            metadata=safe_metadata,
            evaluation_notes=call_record.evaluation_notes,
            llm_failure_kind=(
                LLMProviderFailureKind(call_record.llm_failure_kind)
                if call_record.llm_failure_kind
                else None
            ),
            llm_failure_reason=call_record.llm_failure_reason,
            redacted_transcript=redacted_turns,
            findings=findings,
            rejected_findings=rejected,
            audit_logs=audit_items,
        )
