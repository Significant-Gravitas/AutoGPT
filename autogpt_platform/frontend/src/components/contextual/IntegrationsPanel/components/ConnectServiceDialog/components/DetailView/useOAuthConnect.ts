"use client";

import { toastIfConnectPlanRequired } from "@/components/contextual/PaywallToast/helpers";
import { useContext, useEffect, useRef, useState } from "react";
import { useQueryClient } from "@tanstack/react-query";

import {
  getV1InitiateOauthFlow,
  postV1ExchangeOauthCodeForTokens,
} from "@/app/api/__generated__/endpoints/integrations/integrations";
import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";
import { toast } from "@/components/molecules/Toast/use-toast";
import { invalidateConnectionQueries } from "@/lib/react-query/invalidateConnections";
import { openOAuthPopup, preOpenOAuthPopup } from "@/lib/oauth-popup";
import {
  clearSignInFailure,
  inOneLine,
  isAnswerLost,
  showSignInFailure,
  signInUnknown,
  SIGN_IN_OPENED_IN_TAB,
  toastSignInFailure,
} from "@/lib/sign-in-failure";
import { CredentialsActionsContext } from "@/providers/agent-credentials/credentials-provider";
import { useReadConnectionsAgain } from "@/providers/agent-credentials/useReadConnectionsAgain";
import { useOAuthServer } from "@/components/contextual/OAuthServerField/useOAuthServer";

import { usePinToConnectionsOrg } from "@/providers/agent-credentials/connections-org";
import { pinnedOrgOf } from "@/services/org-team/headers";

import { signInNameOf } from "@/components/contextual/IntegrationsPanel/helpers";
import { useConnectingFor } from "../../owner/ConnectOwner";
import { saidNotBegun } from "../../owner/sign-in-not-begun";

interface Args {
  provider: string;
  onSuccess: (credential?: CredentialsMetaResponse) => void;
  /** Scopes the requesting block needs. Omit for a provider-level connect,
   *  where the provider's default scopes are the whole ask. */
  scopes?: string[];
  /** Existing account to upgrade. The backend unions its scopes with the
   *  requested ones, so a re-auth cannot narrow what the user already had. */
  credentialID?: string;
  request?: RequestInit;
  /** Takes the place of the words here, except where a plan is missing or the
   *  server's answer got lost: that is always said. */
  onError?: (error: unknown) => void;
  /** For a page with a place for what went wrong. Null takes it away again.
   *  Without one it is a message. */
  sayInPage?: (line: string | null) => void;
}

/** Narrows or upgrades a single connect, for callers whose ask depends on
 *  which button was pressed rather than on the hook's arguments. */
interface ConnectRequest {
  scopes?: string[];
  credentialID?: string;
}

/** The connection an upgrade named no longer exists, and a new connection
 *  to this provider needs the account's server, which an upgrade never
 *  asked for. */
class UpgradeTargetGone extends Error {
  credentialID: string;

  constructor(credentialID: string) {
    super("The connection to upgrade no longer exists");
    this.name = "UpgradeTargetGone";
    this.credentialID = credentialID;
  }
}

export function useOAuthConnect({
  provider,
  onSuccess,
  scopes,
  credentialID,
  request,
  onError,
  sayInPage,
}: Args) {
  const queryClient = useQueryClient();
  const credentialsActions = useContext(CredentialsActionsContext);
  const pin = usePinToConnectionsOrg();
  const readConnectionsAgain = useReadConnectionsAgain();
  const [isPending, setIsPending] = useState(false);
  // Whoever gives it on says what became of it.
  const { isForOthers, scopesToAsk, hold, readyToMake } = useConnectingFor();
  const isPendingRef = useRef(false);
  const abortRef = useRef<(() => void) | null>(null);
  const isUnmountedRef = useRef(false);
  const preOpenedWindowRef = useRef<Window | null>(null);
  // The account server a provider like Zendesk signs in on; the caller's
  // view shows its field (OAuthServerField).
  const server = useOAuthServer(provider, credentialID);

  useEffect(() => {
    isUnmountedRef.current = false;
    return () => {
      isUnmountedRef.current = true;
      abortRef.current?.();
      // Close a window pre-opened by a flow still fetching the login URL —
      // its abort isn't registered yet, so the line above can't reach it.
      if (preOpenedWindowRef.current && !preOpenedWindowRef.current.closed) {
        preOpenedWindowRef.current.close();
      }
      preOpenedWindowRef.current = null;
    };
  }, []);

  function connect() {
    return run();
  }

  function connectWith(connectRequest: ConnectRequest) {
    return run(connectRequest);
  }

  async function run(connectRequest?: ConnectRequest) {
    // Ignore re-entry while a flow is in flight: a rapid double-click fires
    // again before the pending state re-renders the button, and a second
    // concurrent flow would overwrite preOpenedWindowRef/abortRef. State
    // isn't readable synchronously here, so track it in a ref.
    // Re-entrancy contract: BLOCK — this button has a single flow target, so
    // a second call is always a duplicate. Deliberately different from
    // useCredentialsInput.executeOAuthFlow, which SUPERSEDES (its next call
    // may target a different credential). Reconcile the two explicitly if
    // this lifecycle is ever extracted into a shared hook.
    if (isPendingRef.current) return;
    const requested = connectRequest?.credentialID ?? credentialID;
    // An upgrade whose connection turned out to be gone signs in afresh.
    const upgradeID =
      requested && requested !== server.goneID ? requested : undefined;
    if (server.rule && !upgradeID && !server.host) {
      server.markTouched();
      return;
    }
    const flowRequest = pin(request);
    const release = hold();
    isPendingRef.current = true;
    setIsPending(true);
    clearSignInFailure();
    sayInPage?.(null);
    // Open the sign-in window synchronously, before the first await — iOS
    // Safari discards the tap's user-gesture context at any async break and
    // then blocks every window.open(), including the new-tab fallback, so
    // nothing would open at all.
    const preOpenedWindow = preOpenOAuthPopup();
    let isHandedOver = false;
    preOpenedWindowRef.current = preOpenedWindow;
    try {
      let wanted = connectRequest?.scopes ?? scopes;
      if (isForOthers) {
        wanted = (await scopesToAsk(provider)) ?? wanted;
        if (isUnmountedRef.current) return;
      }
      // Without the scopes the consent screen grants provider defaults, and
      // a credential missing a required scope never satisfies the caller.
      const initiateResponse = await initiateLogin({
        provider,
        scopes: wanted,
        credentialID: upgradeID,
        // An upgrade signs in on its connection's own server, which the
        // backend reads from the connection; a typed one would only clash.
        server: upgradeID ? undefined : (server.host ?? undefined),
        needsServer: Boolean(server.rule),
        // The list that produced the dead id is stale; refresh it now so a
        // cancelled popup does not make every later click pay the retry too.
        onStaleCredential: () => credentialsActions?.reload(),
        request: flowRequest,
      });
      // customMutator rejects non-2xx, so this branch is unreachable at
      // runtime — it exists only to narrow the discriminated union so the
      // 200-only LoginResponse shape is accessible below.
      if (initiateResponse.status !== 200) {
        throw new Error("Unexpected OAuth initiate response");
      }
      const { login_url, state_token, cancel_url } = initiateResponse.data;

      // Unmounted while the login URL was being fetched — the cleanup
      // already closed the window; don't adopt it.
      if (isUnmountedRef.current) return;

      const { promise, cleanup, popupBlocked, fallbackBlocked } =
        openOAuthPopup(login_url, {
          stateToken: state_token,
          cancelUrl: cancel_url,
          preOpenedWindow,
          timeout: provider === "codex" ? 15 * 60 * 1000 : undefined,
          sameOriginFlow: provider === "codex",
          // BroadcastChannel + localStorage listeners are the only delivery
          // path when the flow runs in a tab without window.opener (the iOS
          // fallback) — the callback page already writes to both.
          useCrossOriginListeners: true,
          acceptMessageTypes: ["oauth_popup_result"],
        });
      // Ownership transferred — the helper closes the window on abort now.
      preOpenedWindowRef.current = null;
      abortRef.current = () => cleanup.abort("unmounted");

      // The browser blocked even the synchronous window.open but the new-tab
      // fallback opened — that tab is easy to miss, so tell the user. Skip
      // the hint when the fallback was blocked too: the promise has already
      // rejected and the catch below shows the correct allow-popups-and-retry
      // message — showing both would contradict each other.
      if (popupBlocked && !fallbackBlocked) {
        toast(SIGN_IN_OPENED_IN_TAB);
      }

      const { code, state } = await promise;
      abortRef.current = null;

      await readyToMake();
      if (isUnmountedRef.current) return;
      isHandedOver = true;
      const exchanged = await postV1ExchangeOauthCodeForTokens(
        provider,
        {
          code,
          state_token: state,
        },
        flowRequest,
      );
      isHandedOver = false;
      clearSignInFailure();

      if (!isForOthers)
        toast({ title: "Connected via OAuth", variant: "success" });
      await invalidateConnectionQueries(queryClient);
      // The provider's in-memory list only reloads off a React Query cache
      // event, which invalidation never emits unless something already
      // subscribed to that query — so ask it directly.
      credentialsActions?.reload();
      // customMutator rejects non-2xx, so a 200 is the only way to get here;
      // the check narrows the union rather than guarding a real branch.
      onSuccess(exchanged.status === 200 ? exchanged.data : undefined);
    } catch (error) {
      // Close the dangling about:blank window only while this flow still
      // owns it — i.e. the error occurred before openOAuthPopup adopted the
      // window. After handoff the ref is nulled and the helper closes the
      // window itself on abort, so it's no longer ours to close.
      if (preOpenedWindowRef.current === preOpenedWindow) {
        preOpenedWindowRef.current = null;
        if (preOpenedWindow && !preOpenedWindow.closed) {
          preOpenedWindow.close();
        }
      }
      if (isUnmountedRef.current) return;
      if (error instanceof UpgradeTargetGone) {
        server.askInsteadOfUpgrading(error.credentialID);
        toast({
          title: "Connection not found",
          description: `That connection no longer exists. Enter the ${server.rule?.label ?? "account's address"} to connect again.`,
        });
        return;
      }
      if (toastIfConnectPlanRequired(error, provider, pinnedOrgOf(flowRequest)))
        return;
      if (saidNotBegun(error)) return;
      if (isHandedOver && isAnswerLost(error)) {
        readConnectionsAgain();
        const unknown = signInUnknown(signInNameOf(provider));
        if (sayInPage) sayInPage(inOneLine(unknown));
        else toast(unknown);
        return;
      }
      if (onError) {
        onError(error);
        return;
      }
      if (sayInPage)
        showSignInFailure(error, signInNameOf(provider), sayInPage);
      else toastSignInFailure(error, signInNameOf(provider));
    } finally {
      isPendingRef.current = false;
      setIsPending(false);
      release();
    }
  }

  return { connect, connectWith, isPending, server };
}

function buildLoginParams(
  scopes?: string[],
  credentialID?: string,
  server?: string,
) {
  const params: { scopes?: string; credential_id?: string; server?: string } =
    {};
  if (scopes?.length) params.scopes = scopes.join(",");
  if (credentialID) params.credential_id = credentialID;
  if (server) params.server = server;
  return Object.keys(params).length > 0 ? params : undefined;
}

interface LoginRequest {
  provider: string;
  scopes?: string[];
  credentialID?: string;
  server?: string;
  /** The provider signs in on each account's own server. */
  needsServer: boolean;
  onStaleCredential?: () => void;
  /** The flow's request options, with the organization it started in. */
  request?: RequestInit;
}

/** The upgrade target comes from an in-memory list that can be stale — the
 *  very staleness this flow exists to survive — and the backend 404s an id it
 *  cannot find. Fall back to a fresh grant rather than leaving a dead button.
 *  Only that 404 retries: the endpoint also 404s a provider without OAuth
 *  support, before it ever reads the upgrade target, and re-sending that
 *  fails identically. A fresh grant on a provider like Zendesk needs the
 *  account's server, so without one it asks the person first. */
async function initiateLogin({
  provider,
  scopes,
  credentialID,
  server,
  needsServer,
  onStaleCredential,
  request,
}: LoginRequest) {
  try {
    return await getV1InitiateOauthFlow(
      provider,
      buildLoginParams(scopes, credentialID, server),
      request,
    );
  } catch (error) {
    if (!credentialID || !isMissingUpgradeTarget(error)) throw error;
    onStaleCredential?.();
    if (needsServer && !server) throw new UpgradeTargetGone(credentialID);
    return getV1InitiateOauthFlow(
      provider,
      buildLoginParams(scopes, undefined, server),
      request,
    );
  }
}

/** Matches only `_prepare_scope_upgrade`'s "Credential to upgrade not found".
 *  If the backend rewords it the retry stops happening and the original 404
 *  surfaces — the behaviour before the retry existed. */
function isMissingUpgradeTarget(error: unknown) {
  const { status, response } = (error ?? {}) as {
    status?: number;
    response?: { detail?: unknown };
  };
  return (
    status === 404 &&
    typeof response?.detail === "string" &&
    response.detail.toLowerCase().includes("upgrade")
  );
}
