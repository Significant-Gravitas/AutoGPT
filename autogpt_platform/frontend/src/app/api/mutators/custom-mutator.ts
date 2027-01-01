import {
  ApiError,
  AuthTokenUnavailableError,
  createRequestHeaders,
  getServerAuthToken,
} from "@/lib/autogpt-server-api/helpers";
import * as Sentry from "@sentry/nextjs";

import { handleRefusedAccount } from "@/lib/auth/account-banned";
import { parseExactJSON } from "@/lib/exact-json";
import { getSystemHeaders } from "@/lib/impersonation";
import { getDatafastAttribution } from "@/services/analytics/datafast-attribution";
import { getPostHogSessionHeader } from "@/services/analytics/posthog-request-context";
import { environment } from "@/services/environment";
import {
  getOrgContextHeaders,
  ORG_HEADER_NAME,
  TEAM_HEADER_NAME,
} from "@/services/org-team/headers";
import {
  handleRefusedScope,
  isSentFromOpenOrganization,
} from "@/services/org-team/lost-organization";
import { transformDates } from "./date-transformer";
import {
  fetchWithFailureLog,
  logClientRequestFailure,
  logServerRequestFailure,
} from "./request-failure-log";

function getBaseURL(): string {
  if (!environment.isServerSide()) {
    return "/api/proxy";
  } else {
    return environment.getAGPTServerBaseUrl();
  }
}

const getBody = async <T>(c: Response | Request): Promise<T> => {
  // 204 No Content responses (and 200s with Content-Length: 0) have no body.
  // Calling .json() on them throws "Unexpected end of JSON input" because the
  // backend may still set Content-Type: application/json on 204s. Short-circuit
  // to null so callers see a normal success rather than a parse error.
  if (
    "status" in c &&
    (c.status === 204 || c.headers.get("Content-Length") === "0")
  ) {
    return null as T;
  }

  const contentType = c.headers.get("content-type");

  if (contentType && contentType.includes("application/json")) {
    return parseExactJSON(await c.text()) as T;
  }

  if (
    contentType &&
    (contentType.includes("application/pdf") ||
      contentType.includes("application/zip") ||
      contentType.startsWith("image/") ||
      contentType.startsWith("video/"))
  ) {
    return c.blob() as Promise<T>;
  }

  return c.text() as Promise<T>;
};

export const customMutator = async <
  T extends { data: any; status: number; headers: Headers },
>(
  url: string,
  options: RequestInit,
): Promise<T> => {
  const requestOptions = options;
  const method = (requestOptions.method || "GET") as
    | "GET"
    | "POST"
    | "PUT"
    | "DELETE"
    | "PATCH";
  const data = requestOptions.body;
  let headers: Record<string, string> = {
    ...((requestOptions.headers as Record<string, string>) || {}),
  };

  // A create flow can pin an explicit team (X-Team-Id: <id>) or force org-home
  // scope (X-Team-Id: "" sentinel) via Orval's request options. The empty
  // sentinel means "ignore the active-team context and create in org-home";
  // strip it here so an empty value never reaches the backend on any path.
  const requestHeaders = requestOptions.headers as
    | Record<string, string>
    | undefined;
  const perRequestOrgId = requestHeaders?.[ORG_HEADER_NAME];
  const perRequestTeamId = requestHeaders?.[TEAM_HEADER_NAME];
  const forcePersonalScope = perRequestOrgId === "";
  const forceOrgHome = perRequestTeamId === "";
  if (forcePersonalScope) {
    delete headers[ORG_HEADER_NAME];
  }
  if (forceOrgHome) {
    delete headers[TEAM_HEADER_NAME];
  }

  if (environment.isClientSide()) {
    const traceData = Sentry.getTraceData?.() ?? {};
    for (const [key, value] of Object.entries(traceData)) {
      if (typeof value === "string") {
        headers[key] = value;
      }
    }
    Object.assign(headers, getSystemHeaders());
    Object.assign(headers, getDatafastAttribution());
    Object.assign(headers, getPostHogSessionHeader());
    // Active org/team context — the backend scopes tenancy by these headers
    // (personal-org fallback when absent).
    Object.assign(headers, getOrgContextHeaders());
    // A per-request team choice wins over the store-derived context: an
    // explicit id pins that team; the org-home sentinel drops the team header
    // so the create lands in org-home even when a team is active in the nav.
    if (forcePersonalScope) {
      delete headers[ORG_HEADER_NAME];
    } else if (perRequestOrgId) {
      headers[ORG_HEADER_NAME] = perRequestOrgId;
    }
    if (forceOrgHome) {
      delete headers[TEAM_HEADER_NAME];
    } else if (perRequestTeamId) {
      headers[TEAM_HEADER_NAME] = perRequestTeamId;
    }
  }

  const isFormData = data instanceof FormData;
  const contentType = isFormData ? "multipart/form-data" : "application/json";

  // Currently, only two content types are handled here: application/json and multipart/form-data
  // For POST/PUT/PATCH requests, always set Content-Type to application/json if not FormData
  // This is required by the proxy even for requests without a body
  if (
    !isFormData &&
    !headers["Content-Type"] &&
    ["POST", "PUT", "PATCH"].includes(method)
  ) {
    headers["Content-Type"] = "application/json";
  }

  const baseUrl = getBaseURL();

  // The caching in React Query in our system depends on the url, so the base_url could be different for the server and client sides.
  // here url also contains encoded query params
  const fullUrl = `${baseUrl}${url}`;

  if (environment.isServerSide()) {
    try {
      const token = await getServerAuthToken();
      const authHeaders = createRequestHeaders(token, !!data, contentType);
      headers = { ...headers, ...authHeaders };
    } catch (error) {
      // A signed-in request must not go out without its token.
      if (error instanceof AuthTokenUnavailableError) throw error;
      console.warn("Failed to get server auth token:", error);
    }
  }

  const isFromOpenOrganization = isSentFromOpenOrganization(
    headers[ORG_HEADER_NAME],
  );
  const response = await fetchWithFailureLog(fullUrl, {
    ...requestOptions,
    method,
    headers,
    body: data,
  });

  // Check if response is a redirect (3xx) and redirect is allowed
  const allowRedirect = requestOptions.redirect !== "error";
  const isRedirect = response.status >= 300 && response.status < 400;

  // For redirect responses, return early without trying to parse body
  if (allowRedirect && isRedirect) {
    return {
      status: response.status,
      data: null,
      headers: response.headers,
    } as T;
  }

  if (!response.ok) {
    let responseData: any = null;
    try {
      responseData = await getBody<any>(response);
    } catch (error) {
      console.warn("Failed to parse error response body:", error);
      responseData = { error: "Failed to parse response" };
    }

    const rawDetail = responseData?.detail;
    const detail = Array.isArray(rawDetail)
      ? rawDetail
          .map((e: unknown) =>
            e && typeof e === "object" && "msg" in e
              ? String((e as { msg: unknown }).msg)
              : JSON.stringify(e),
          )
          .join("; ")
      : typeof rawDetail === "string"
        ? rawDetail
        : typeof rawDetail?.message === "string"
          ? rawDetail.message
          : rawDetail != null
            ? JSON.stringify(rawDetail)
            : undefined;

    const errorMessage =
      detail ||
      responseData?.message ||
      response.statusText ||
      `HTTP ${response.status}`;

    const failure = {
      status: response.status,
      method,
      url: fullUrl.replace(baseUrl, ""), // Show relative URL for cleaner logs
      errorMessage,
      responseData,
    };

    if (environment.isServerSide()) {
      logServerRequestFailure(failure);
    } else {
      logClientRequestFailure(failure);
      handleRefusedAccount(response.status, responseData);
      if (isFromOpenOrganization) {
        handleRefusedScope(
          response.status,
          responseData,
          headers[ORG_HEADER_NAME],
          headers[TEAM_HEADER_NAME],
        );
      }
    }

    throw new ApiError(errorMessage, response.status, responseData);
  }

  const responseData = await getBody<unknown>(response);

  // Transform ISO date strings to Date objects in the response data
  const transformedData =
    responseData instanceof Blob ? responseData : transformDates(responseData);

  return {
    status: response.status,
    data: transformedData,
    headers: response.headers,
  } as T;
};
