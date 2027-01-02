import {
  postV2ExchangeOauthCodeForMcpTokens,
  postV2InitiateOauthLoginForAnMcpServer,
} from "@/app/api/__generated__/endpoints/mcp/mcp";
import {
  getAPIResponseError,
  getErrorCode,
  getErrorMessage,
  getErrorStatus,
} from "@/lib/mcp-errors";
import { OAuthCallbackError } from "@/lib/oauth-callback";
import {
  OAUTH_ERROR_FLOW_TIMED_OUT,
  OAUTH_ERROR_WINDOW_CLOSED,
  openOAuthPopup,
  preOpenOAuthPopup,
} from "@/lib/oauth-popup";
import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";
import { getOrgContextHeaders } from "@/services/org-team/headers";

interface Args {
  serverURL: string;
  scopes?: string[];
  signal: AbortSignal;
  request?: RequestInit;
  /** Awaited once the person has signed in, before the connection is made. */
  beforeExchange?: () => Promise<void>;
  exchange?: (
    code: string,
    state: string,
    iss?: string,
  ) => Promise<
    Pick<CredentialsMetaResponse, "id" | "provider" | "type"> &
      Partial<CredentialsMetaResponse>
  >;
}

/** Mirrors `NO_OAUTH_CODE` in `backend/api/features/mcp/routes.py`. */
export const NO_OAUTH_CODE = "no_oauth";

export const NOT_APPROVED_YET =
  "The service may not have approved AutoGPT yet: some only let in apps they've approved. Nothing changed.";

const WINDOW_LEFT: ReadonlySet<string> = new Set([
  OAUTH_ERROR_WINDOW_CLOSED,
  OAUTH_ERROR_FLOW_TIMED_OUT,
]);

/** A sign-in that named AutoGPT by its client metadata document and came back
 *  without a code or a reason. A server that keeps a list of approved apps may
 *  turn others away on its own page, which this page can't see, so a closed or
 *  abandoned window says as much as an unexplained error sent back. A cancel,
 *  an account the service refused, and an error that says why stay as they
 *  are. */
export function asNotApprovedYet(error: unknown) {
  const unexplained =
    error instanceof OAuthCallbackError
      ? error.reason === "failed" && !error.explanation
      : error instanceof Error && WINDOW_LEFT.has(error.message);
  return unexplained
    ? new OAuthCallbackError("failed", NOT_APPROVED_YET)
    : error;
}

export async function connectMCPOAuth({
  serverURL,
  scopes,
  signal,
  beforeExchange,
  exchange,
  request = {
    headers: { "X-Org-Id": "", "X-Team-Id": "", ...getOrgContextHeaders() },
  },
}: Args) {
  signal.throwIfAborted();
  const preOpenedWindow = preOpenOAuthPopup();
  let ownsBlankWindow = true;
  let abortPopup: (() => void) | undefined;
  function cancel() {
    if (abortPopup) abortPopup();
    else if (ownsBlankWindow) {
      ownsBlankWindow = false;
      if (preOpenedWindow && !preOpenedWindow.closed) preOpenedWindow.close();
    }
  }
  signal.addEventListener("abort", cancel, { once: true });
  try {
    let login;
    try {
      login = await postV2InitiateOauthLoginForAnMcpServer(
        {
          server_url: serverURL,
          ...(scopes === undefined ? {} : { scopes }),
        },
        { ...request, signal },
      );
      signal.throwIfAborted();
      if (login.status !== 200)
        throw getAPIResponseError(login.status, login.data);
    } catch (error) {
      signal.throwIfAborted();
      // The login route writes eight different 400s, each explaining a
      // different failure. Returning a bare null threw all of them away and
      // told the user to find an API token, even when the real cause was a
      // failed client registration on a server that does support OAuth. Hand
      // the reason back, with the route's own verdict on whether this server
      // has any OAuth to offer, so the caller can show one and branch on the
      // other instead of reading the prose.
      if (getErrorStatus(error) === 400)
        return {
          reason: getErrorMessage(error),
          noOAuth: getErrorCode(error) === NO_OAUTH_CODE,
        } as const;
      throw error;
    }
    signal.throwIfAborted();
    const { login_url, state_token, uses_client_metadata_document } =
      login.data;
    if (preOpenedWindow?.closed) throw new Error(OAUTH_ERROR_WINDOW_CLOSED);
    const { promise, cleanup } = openOAuthPopup(login_url, {
      stateToken: state_token,
      preOpenedWindow,
      useCrossOriginListeners: true,
    });
    abortPopup = function () {
      cleanup.abort();
    };
    if (signal.aborted) cancel();
    signal.throwIfAborted();
    const result = await promise.catch((error: unknown) => {
      throw uses_client_metadata_document ? asNotApprovedYet(error) : error;
    });
    signal.throwIfAborted();
    await beforeExchange?.();
    signal.throwIfAborted();
    return await exchangeCode(result, state_token, {
      exchange,
      request,
      signal,
    }).catch((error: unknown) => {
      signal.throwIfAborted();
      // A server that turned AutoGPT away at its token endpoint has no OAuth
      // for us either, so the caller offers what a login without it would.
      if (getErrorCode(error) !== NO_OAUTH_CODE) throw error;
      return { reason: getErrorMessage(error), noOAuth: true } as const;
    });
  } finally {
    signal.removeEventListener("abort", cancel);
    if (!abortPopup) cancel();
  }
}

interface ExchangeArgs {
  exchange: Args["exchange"];
  request: RequestInit;
  signal: AbortSignal;
}

async function exchangeCode(
  result: { code: string; iss?: string },
  stateToken: string,
  { exchange, request, signal }: ExchangeArgs,
) {
  if (exchange) {
    const credential = await exchange(result.code, stateToken, result.iss);
    signal.throwIfAborted();
    return {
      ...credential,
      title: credential.title ?? null,
      scopes: credential.scopes ?? null,
      username: credential.username ?? null,
    };
  }
  const exchanged = await postV2ExchangeOauthCodeForMcpTokens(
    { code: result.code, state_token: stateToken, iss: result.iss },
    { ...request, signal },
  );
  signal.throwIfAborted();
  if (exchanged.status !== 200)
    throw getAPIResponseError(exchanged.status, exchanged.data);
  return exchanged.data;
}
