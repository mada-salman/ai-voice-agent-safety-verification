import type {
  DashboardCallDetail,
  DashboardCallsList,
  DashboardOverview,
  DashboardPolicies,
  DashboardTrends,
  LLMProvider,
  Verdict,
} from "./types";

const API_BASE = (import.meta.env.VITE_API_BASE_URL || "/api/v1").replace(/\/+$/, "");

async function requestJson<T>(path: string, signal?: AbortSignal): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    method: "GET",
    headers: { Accept: "application/json" },
    signal,
  });

  if (!response.ok) {
    let message = `HTTP ${response.status}`;
    try {
      const errBody = await response.json();
      if (errBody?.error?.message) {
        message = `${errBody.error.code || "ERROR"}: ${errBody.error.message}`;
      }
    } catch {
      // Fallback to HTTP status message
    }
    throw new Error(message);
  }

  return (await response.json()) as T;
}

export interface CallQueryParams {
  page: number;
  pageSize: number;
  verdict?: Verdict | "";
  provider?: LLMProvider | "";
  isMock?: "" | "true" | "false";
  search?: string;
}

export const dashboardApi = {
  getOverview(signal?: AbortSignal): Promise<DashboardOverview> {
    return requestJson<DashboardOverview>("/dashboard/overview", signal);
  },

  getTrends(
    granularity: "hour" | "day",
    days: number,
    signal?: AbortSignal
  ): Promise<DashboardTrends> {
    const params = new URLSearchParams({
      granularity,
      days: String(days),
    });
    return requestJson<DashboardTrends>(`/dashboard/trends?${params.toString()}`, signal);
  },

  getPolicies(signal?: AbortSignal): Promise<DashboardPolicies> {
    return requestJson<DashboardPolicies>("/dashboard/policies", signal);
  },

  getCalls(params: CallQueryParams, signal?: AbortSignal): Promise<DashboardCallsList> {
    const qs = new URLSearchParams({
      page: String(params.page),
      page_size: String(params.pageSize),
    });
    if (params.verdict) qs.set("verdict", params.verdict);
    if (params.provider) qs.set("provider", params.provider);
    if (params.isMock) qs.set("is_mock", params.isMock);
    if (params.search && params.search.trim()) qs.set("search", params.search.trim());
    return requestJson<DashboardCallsList>(`/dashboard/calls?${qs.toString()}`, signal);
  },

  getCallDetail(callId: string, signal?: AbortSignal): Promise<DashboardCallDetail> {
    return requestJson<DashboardCallDetail>(
      `/dashboard/calls/${encodeURIComponent(callId)}`,
      signal
    );
  },
};
