"use client";

import { toastIfConnectPlanRequired } from "@/components/contextual/PaywallToast/helpers";
import { useCallback, useContext, useEffect, useRef, useState } from "react";
import { useQueryClient } from "@tanstack/react-query";

import {
  postV1InitiateDeviceCodeOauthFlow,
  postV1PollDeviceCodeOauthFlowForCompletion,
} from "@/app/api/__generated__/endpoints/integrations/integrations";
import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";
import {
  useConnectingFor,
  useHoldWhile,
} from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/owner/ConnectOwner";
import { saidNotBegun } from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/owner/sign-in-not-begun";
import { toast } from "@/components/molecules/Toast/use-toast";
import type { CredentialsProviderName } from "@/lib/autogpt-server-api/types";
import { invalidateConnectionQueries } from "@/lib/react-query/invalidateConnections";
import { CredentialsActionsContext } from "@/providers/agent-credentials/credentials-provider";
import { usePinToConnectionsOrg } from "@/providers/agent-credentials/connections-org";
import { pinnedOrgOf } from "@/services/org-team/headers";
import { getMicrosoftSetupReason } from "@/lib/microsoft-setup";
import { OAuthCallbackError } from "@/lib/oauth-callback";
import { OAUTH_ERROR_FLOW_TIMED_OUT } from "@/lib/oauth-popup";
import { clearSignInFailure, toastSignInFailure } from "@/lib/sign-in-failure";
import { signInNameOf } from "@/components/contextual/IntegrationsPanel/helpers";

interface Args {
  provider: string;
  /**
   * Receives the credential the poll returned, so a caller that has to select
   * it (the builder's credentials input) doesn't have to re-fetch and guess
   * which of the provider's credentials is the new one.
   */
  onSuccess: (credentials?: CredentialsMetaResponse) => void;
  scopes?: string[];
  /** Adds the scopes to this connection; another account is then refused. */
  credentialID?: string;
  onError?: (error: unknown) => void;
}

type Phase = "idle" | "awaiting_user" | "polling" | "done" | "error";

const MAX_CONSECUTIVE_POLL_FAILURES = 3;

export function useDeviceAuthConnect({
  provider,
  onSuccess,
  scopes,
  credentialID,
  onError,
}: Args) {
  const queryClient = useQueryClient();
  const credentialsActions = useContext(CredentialsActionsContext);
  const pin = usePinToConnectionsOrg();
  const [phase, setPhase] = useState<Phase>("idle");
  // Whoever gives it on says what became of it.
  const { isForOthers, scopesToAsk, hold, readyToMake } = useConnectingFor();
  useHoldWhile(phase === "awaiting_user" || phase === "polling");
  const [userCode, setUserCode] = useState("");
  const [verificationUrl, setVerificationUrl] = useState("");

  const isUnmountedRef = useRef(false);
  const pollingRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const intervalRef = useRef(5);
  // Identifies the live loop. Clearing the timeout cannot cancel a request
  // already in flight, so a cancel mid-round-trip would let the resolved poll
  // re-arm the loop — and two overlapping connect() calls would leave two live
  // loops with only the newest in pollingRef. Each loop captures its id and
  // stops if it is no longer the current one.
  const runIdRef = useRef(0);
  // A flow stays open ~10 minutes. One blip in that window must not end it.
  const consecutiveFailuresRef = useRef(0);

  useEffect(() => {
    // Reset on mount: the ref survives a remount (StrictMode, or reopening the
    // dialog), and a stale  would make every callback below no-op.
    isUnmountedRef.current = false;
    return () => {
      isUnmountedRef.current = true;
      if (pollingRef.current) clearTimeout(pollingRef.current);
    };
  }, []);

  const stopPolling = useCallback(() => {
    if (pollingRef.current) {
      clearTimeout(pollingRef.current);
      pollingRef.current = null;
    }
  }, []);

  const poll = useCallback(
    async (token: string, runId: number, request: RequestInit) => {
      if (isUnmountedRef.current || runId !== runIdRef.current) return;

      try {
        const response = await postV1PollDeviceCodeOauthFlowForCompletion(
          provider,
          { state_token: token },
          request,
        );

        if (isUnmountedRef.current || runId !== runIdRef.current) return;

        if (response.status !== 200) {
          throw new Error("Device auth poll failed");
        }
        consecutiveFailuresRef.current = 0;
        const { status, credentials } = response.data;

        if (status === "approved") {
          const release = hold();
          clearSignInFailure();
          setPhase("done");
          stopPolling();
          if (!isForOthers)
            toast({ title: "Connected via device auth", variant: "success" });
          await invalidateConnectionQueries(queryClient);
          // Seed the credentials store directly. Invalidating the query keys
          // does not reach it — it is separate state filled by loadCredentials
          // — so without this the caller selects an id the store has never
          // seen, and `useCredentialsInput` reports the brand-new credential
          // as removed and deselects it. The OAuth path gets this for free
          // via `oAuthCallback`.
          if (credentials && !isForOthers) {
            credentialsActions?.upsert(
              provider as CredentialsProviderName,
              credentials,
            );
          }
          onSuccess(credentials ?? undefined);
          release();
          return;
        }

        if (status === "slow_down") {
          intervalRef.current = Math.min(intervalRef.current + 5, 30);
        }

        if (status === "denied" || status === "expired") {
          setPhase("error");
          stopPolling();
          if (onError) {
            onError(
              new Error(
                status === "denied"
                  ? "access_denied"
                  : "The sign-in code expired. Please try again.",
              ),
            );
            return;
          }
          toastSignInFailure(
            status === "denied"
              ? new OAuthCallbackError("canceled", null)
              : new Error(OAUTH_ERROR_FLOW_TIMED_OUT),
            signInNameOf(provider),
          );
          return;
        }

        // pending or slow_down — schedule next poll
        pollingRef.current = setTimeout(
          () => poll(token, runId, request),
          intervalRef.current * 1000,
        );
      } catch (error) {
        if (isUnmountedRef.current || runId !== runIdRef.current) return;
        if (onError && getMicrosoftSetupReason(error)) {
          setPhase("error");
          stopPolling();
          onError(error);
          return;
        }

        // The device code is still valid at the provider for the rest of the
        // window, so a wifi switch or a proxy 502 should not force the user to
        // start over with a code they have already entered.
        consecutiveFailuresRef.current += 1;
        if (consecutiveFailuresRef.current < MAX_CONSECUTIVE_POLL_FAILURES) {
          pollingRef.current = setTimeout(
            () => poll(token, runId, request),
            intervalRef.current * 1000,
          );
          return;
        }

        setPhase("error");
        stopPolling();
        if (onError) {
          onError(error);
          return;
        }
        toastSignInFailure(error, signInNameOf(provider));
      }
    },
    [
      provider,
      onSuccess,
      queryClient,
      stopPolling,
      credentialsActions,
      onError,
      isForOthers,
    ],
  );

  async function connect() {
    // A second click would strand the first poll loop, which keeps polling a
    // token nothing reads any more. Bumping the run id also retires any poll
    // already in flight, which clearing the timeout cannot do.
    stopPolling();
    const runId = ++runIdRef.current;
    consecutiveFailuresRef.current = 0;
    // Approving can take minutes.
    const request = pin();
    setPhase("awaiting_user");
    clearSignInFailure();
    try {
      let wanted = scopes;
      if (isForOthers) {
        wanted = (await scopesToAsk(provider)) ?? wanted;
        if (isUnmountedRef.current || runId !== runIdRef.current) return;
      }
      const response = await postV1InitiateDeviceCodeOauthFlow(
        provider,
        {
          ...(wanted?.length ? { scopes: wanted.join(",") } : {}),
          ...(credentialID ? { credential_id: credentialID } : {}),
        },
        request,
      );

      if (isUnmountedRef.current || runId !== runIdRef.current) return;

      if (response.status !== 200) {
        throw new Error("Device auth initiation failed");
      }
      const data = response.data;
      setUserCode(data.user_code);
      setVerificationUrl(
        data.verification_url_complete || data.verification_url,
      );
      // Clamp: this drives a setTimeout, so a 0 or absurd value from the
      // provider would either spin the loop or stall it forever.
      intervalRef.current = Math.min(Math.max(data.interval || 5, 1), 60);

      // The poll that finds it approved makes the connection.
      await readyToMake();
      if (isUnmountedRef.current || runId !== runIdRef.current) return;

      // Start polling. Use the clamped value, not the raw one — an upstream
      // `interval: 0` would otherwise spin the first poll immediately.
      setPhase("polling");
      pollingRef.current = setTimeout(
        () => poll(data.state_token, runId, request),
        intervalRef.current * 1000,
      );
    } catch (error) {
      if (isUnmountedRef.current || runId !== runIdRef.current) return;
      setPhase("error");
      if (toastIfConnectPlanRequired(error, provider, pinnedOrgOf(request)))
        return;
      if (saidNotBegun(error)) return;
      if (onError) {
        onError(error);
        return;
      }
      toastSignInFailure(error, signInNameOf(provider));
    }
  }

  function cancel() {
    // Retires any in-flight poll as well as the scheduled one.
    runIdRef.current += 1;
    stopPolling();
    setPhase("idle");
    setUserCode("");
    setVerificationUrl("");
  }

  return {
    connect,
    cancel,
    phase,
    userCode,
    verificationUrl,
  };
}
