"use client";

import { useEffect, useRef, useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";
import type { MCPAuthScheme } from "@/lib/mcp-auth";
import { getErrorMessage } from "@/lib/mcp-errors";
import { normalizeMcpUrl } from "@/lib/mcp-url";
import {
  clearSignInFailure,
  serverNameOf,
  showHandedOverFailure,
  showSignInFailure,
} from "@/lib/sign-in-failure";
import { invalidateConnectionQueries } from "@/lib/react-query/invalidateConnections";
import { connectMCPOAuth } from "@/lib/mcp-oauth";
import { usePinToConnectionsOrg } from "@/providers/agent-credentials/connections-org";
import { useReadConnectionsAgain } from "@/providers/agent-credentials/useReadConnectionsAgain";
import { storeMCPToken } from "./storeMCPToken";
import { useMCPManualAuth } from "./useMCPManualAuth";
import { useConnectingFor } from "../../owner/ConnectOwner";

interface Args {
  onSuccess: (credential?: CredentialsMetaResponse) => void;
  /** From our catalog; any other server goes by its address. */
  serviceName?: string;
  initialServerURL: string;
  allowedAuthMethods?: ("oauth" | MCPAuthScheme)[];
  oauthScopes?: string[] | null;
  oauthWriteScopes?: string[];
}

export function useMCPConnectPanel({
  onSuccess,
  serviceName,
  initialServerURL,
  allowedAuthMethods = ["oauth", "bearer", "basic"],
  oauthScopes,
  oauthWriteScopes = [],
}: Args) {
  const queryClient = useQueryClient();
  const pin = usePinToConnectionsOrg();
  const readConnectionsAgain = useReadConnectionsAgain();
  const [serverURL, setServerURL] = useState(initialServerURL);
  const initialPhase =
    allowedAuthMethods[0] === "oauth" ? "form" : "manual-token";
  const [phase, setPhase] = useState(initialPhase);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const { hold, readyToMake } = useConnectingFor();
  const [allowChanges, setAllowChanges] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const activeRequest = useRef<AbortController | null>(null);
  useEffect(() => () => activeRequest.current?.abort(), []);

  const manualSchemes = allowedAuthMethods.filter(
    (method): method is MCPAuthScheme => method !== "oauth",
  );
  const canUseOAuth = allowedAuthMethods.includes("oauth");
  const manual = useMCPManualAuth(serverURL, manualSchemes);
  const trimmedURL = serverURL.trim();
  const validURL = isValidHttpURL(trimmedURL);
  const canConnect = validURL && !isSubmitting && canUseOAuth;
  const canSubmitToken =
    validURL &&
    !isSubmitting &&
    manualSchemes.length > 0 &&
    manual.token.trim().length > 0;

  async function handleConnect() {
    if (
      !canConnect ||
      (activeRequest.current && !activeRequest.current.signal.aborted)
    )
      return;
    setError(null);
    clearSignInFailure();
    setIsSubmitting(true);
    const release = hold();
    const signal = startRequest();
    let isHandedOver = false;
    try {
      const credential = await connectMCPOAuth({
        serverURL: trimmedURL,
        scopes:
          oauthScopes == null
            ? undefined
            : [
                ...new Set([
                  ...oauthScopes,
                  ...(allowChanges ? oauthWriteScopes : []),
                ]),
              ],
        signal,
        request: pin(),
        beforeExchange: async () => {
          await readyToMake();
          isHandedOver = true;
        },
      });
      isHandedOver = false;
      signal.throwIfAborted();
      if (!credential || "reason" in credential) {
        const reason =
          credential && "reason" in credential ? credential.reason : undefined;
        // Only "this server has no OAuth" should push the user at the manual
        // token tab; every other 400 is its own problem and says so. The route
        // makes that call and sends `no_oauth`, because the same verdict comes
        // back under two quite different messages.
        const noOAuth =
          !credential || ("noOAuth" in credential && credential.noOAuth);
        if (noOAuth && manualSchemes.length) setPhase("manual-token");
        setError(
          reason ??
            (manualSchemes.length
              ? "This server doesn't support OAuth sign-in. Choose how its API credential should be sent."
              : "Sign-in is unavailable for this connection. Check its setup instructions and try again."),
        );
        return;
      }
      clearSignInFailure();
      await invalidateConnectionQueries(queryClient);
      signal.throwIfAborted();
      onSuccess(credential);
    } catch (error) {
      if (signal.aborted) return;
      const service = serviceName ?? serverNameOf(trimmedURL);
      if (!isHandedOver) showSignInFailure(error, service, setError);
      else if (showHandedOverFailure(error, service, setError))
        readConnectionsAgain();
    } finally {
      release();
      if (activeRequest.current?.signal === signal) {
        activeRequest.current = null;
        if (!signal.aborted) setIsSubmitting(false);
      }
    }
  }

  async function handleSubmitToken() {
    if (
      !canSubmitToken ||
      (activeRequest.current && !activeRequest.current.signal.aborted)
    )
      return;
    const invalid = manual.validateToken();
    if (invalid) {
      setError(invalid);
      return;
    }
    setError(null);
    clearSignInFailure();
    setIsSubmitting(true);
    const release = hold();
    const request = pin();
    const signal = startRequest();
    try {
      await readyToMake();
      const credential = await storeMCPToken(
        trimmedURL,
        manual.token.trim(),
        manual.scheme,
        signal,
        request,
      );
      signal.throwIfAborted();
      await invalidateConnectionQueries(queryClient);
      signal.throwIfAborted();
      onSuccess(credential);
    } catch (error) {
      if (signal.aborted) return;
      setError(getErrorMessage(error));
    } finally {
      release();
      if (activeRequest.current?.signal === signal) {
        activeRequest.current = null;
        if (!signal.aborted) setIsSubmitting(false);
      }
    }
  }

  function handleSwitchToOAuth() {
    if (!canUseOAuth) return;
    activeRequest.current?.abort();
    setIsSubmitting(false);
    setPhase("form");
    manual.reset();
    setError(null);
  }

  function handleSwitchToToken() {
    if (!manualSchemes.length) return;
    activeRequest.current?.abort();
    setIsSubmitting(false);
    setPhase("manual-token");
    setError(null);
  }

  function handleServerURLChange(nextURL: string) {
    // Compare the whole URL, not just the origin: two tenants on one host
    // differ only by path, and keeping the typed token across that change
    // would submit one tenant's secret to another.
    const changed = normalizeMcpUrl(serverURL) !== normalizeMcpUrl(nextURL);
    setServerURL(nextURL);
    if (!changed) return;
    activeRequest.current?.abort();
    setIsSubmitting(false);
    manual.reset();
    setAllowChanges(false);
    setPhase(initialPhase);
    setError(null);
  }

  function startRequest() {
    activeRequest.current?.abort();
    const controller = new AbortController();
    activeRequest.current = controller;
    return controller.signal;
  }

  return {
    serverURL,
    token: manual.token,
    phase,
    isSubmitting,
    error,
    allowChanges,
    setAllowChanges,
    authScheme: manual.scheme,
    selectScheme: manual.selectScheme,
    manualSchemes,
    canUseOAuth,
    canConnect,
    canSubmitToken,
    handleConnect,
    handleSubmitToken,
    handleSwitchToOAuth,
    handleSwitchToToken,
    handleServerURLChange,
    handleTokenChange: manual.handleTokenChange,
  };
}

function isValidHttpURL(value: string) {
  try {
    const url = new URL(value);
    return url.protocol === "https:" || url.protocol === "http:";
  } catch {
    return false;
  }
}
