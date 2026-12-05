"""Read-only monitoring dashboard endpoints under /api/v1/dashboard."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from src.api.dependencies import get_app_settings, get_db_session
from src.config import LLMProvider, Settings
from src.models.dashboard import (
    DashboardCallDetailResponse,
    DashboardCallsListResponse,
    DashboardOverviewResponse,
    DashboardPoliciesResponse,
    DashboardTrendsResponse,
)
from src.models.enums import Verdict
from src.services.dashboard import DashboardService

router = APIRouter(prefix="/dashboard", tags=["Dashboard"])


@router.get(
    "/overview",
    response_model=DashboardOverviewResponse,
    summary="Get aggregated call safety overview KPIs",
)
def get_dashboard_overview(
    session: Session = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> DashboardOverviewResponse:
    """Return real PostgreSQL-backed safety overview metrics and provider attribution."""
    return DashboardService(session, settings).get_overview()


@router.get(
    "/trends",
    response_model=DashboardTrendsResponse,
    summary="Get time-bucketed evaluation volume, verdict, and risk trends",
)
def get_dashboard_trends(
    granularity: Literal["hour", "day"] = Query(default="day"),
    days: int = Query(default=30, ge=1, le=365),
    session: Session = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> DashboardTrendsResponse:
    """Return time-series trends derived from persisted evaluation timestamps."""
    return DashboardService(session, settings).get_trends(
        granularity=granularity,
        days=days,
    )


@router.get(
    "/policies",
    response_model=DashboardPoliciesResponse,
    summary="Get policy violation counts, severity totals, and top triggered rules",
)
def get_dashboard_policies(
    session: Session = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> DashboardPoliciesResponse:
    """Return active violation breakdown by policy ID and severity."""
    return DashboardService(session, settings).get_policy_analytics()


@router.get(
    "/calls",
    response_model=DashboardCallsListResponse,
    summary="Get paginated and filtered recent evaluated calls",
)
def get_dashboard_calls(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    verdict: Verdict | None = Query(default=None),
    provider: LLMProvider | None = Query(default=None),
    is_mock: bool | None = Query(default=None),
    search: str | None = Query(default=None, max_length=128),
    session: Session = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> DashboardCallsListResponse:
    """Return stably paginated call summaries with optional verdict/provider/search filters."""
    return DashboardService(session, settings).list_calls(
        page=page,
        page_size=page_size,
        verdict=verdict,
        provider=provider,
        is_mock=is_mock,
        search=search,
    )


@router.get(
    "/calls/{call_id}",
    response_model=DashboardCallDetailResponse,
    summary="Get safe call evaluation summary, findings, redacted transcript, and audit logs",
)
def get_dashboard_call_detail(
    call_id: str,
    session: Session = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> DashboardCallDetailResponse:
    """Return privacy-preserving detail view for a single call."""
    return DashboardService(session, settings).get_call_detail(call_id)
