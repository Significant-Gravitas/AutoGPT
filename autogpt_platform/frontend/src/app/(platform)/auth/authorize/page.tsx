"use client";

import { useState, useSyncExternalStore } from "react";
import { useSearchParams } from "next/navigation";
import { AuthCard } from "@/components/auth/AuthCard";
import { Text } from "@/components/atoms/Text/Text";
import { Button } from "@/components/atoms/Button/Button";
import { LoadingSpinner } from "@/components/atoms/LoadingSpinner/LoadingSpinner";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";
import {
  postOauthAuthorize,
  postOauthDenyAuthorization,
  useGetOauthGetOauthAppInfo,
} from "@/app/api/__generated__/endpoints/oauth/oauth";
import type { APIKeyPermission } from "@/app/api/__generated__/models/aPIKeyPermission";
import { SCOPE_DESCRIPTIONS } from "@/lib/api-key-scopes";
import { CheckmarkBadge01Icon, Image01Icon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { ApiError } from "@/lib/autogpt-server-api/helpers";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { computerNameFor } from "@/lib/computer-name";
import { ImpersonationState } from "@/lib/impersonation";
import { ClientIdentity } from "./components/ClientIdentity";
import { ConnectThisComputer } from "./components/ConnectThisComputer";
import { LocalAppNotice } from "./components/LocalAppNotice";
import { UnreviewedAppNotice } from "./components/UnreviewedAppNotice";
import {
  appInfoErrorTitle,
  connectsThisComputer,
  staysOnThisDevice,
} from "./helpers";

export default function AuthorizePage() {
  const searchParams = useSearchParams();

  // Extract OAuth parameters from URL
  const clientID = searchParams.get("client_id");
  const redirectURI = searchParams.get("redirect_uri");
  const scope = searchParams.get("scope");
  const state = searchParams.get("state");
  const codeChallenge = searchParams.get("code_challenge");
  const codeChallengeMethod =
    searchParams.get("code_challenge_method") || "S256";
  const responseType = searchParams.get("response_type") || "code";

  // Parse requested scopes
  const requestedScopes = scope?.split(" ").filter(Boolean) || [];

  // Fetch application info using generated hook
  const {
    data: appInfoResponse,
    isLoading,
    error,
    refetch,
  } = useGetOauthGetOauthAppInfo(
    encodeURIComponent(clientID || ""),
    { redirect_uri: redirectURI },
    {
      query: {
        enabled: !!clientID && !!redirectURI,
        staleTime: Infinity,
        refetchOnMount: false,
        refetchOnWindowFocus: false,
        refetchOnReconnect: false,
        // Each attempt can count against the user's new-client limit, and a
        // 429 or 503 already says to try again shortly.
        retry: false,
      },
    },
  );

  const appInfo = appInfoResponse?.status === 200 ? appInfoResponse.data : null;

  // Validate required parameters
  const missingParams: string[] = [];
  if (!clientID) missingParams.push("client_id");
  if (!redirectURI) missingParams.push("redirect_uri");
  if (!scope) missingParams.push("scope");
  if (!state) missingParams.push("state");
  if (!codeChallenge) missingParams.push("code_challenge");

  // The account the computer would be connected to. An admin acting as
  // someone else approves for that person (the same read puts their id on
  // the request), whose address the page does not have: it names nobody
  // rather than the wrong account.
  const signedInAs = useAuthStore((store) => store.user?.email ?? null);
  const account = ImpersonationState.get() ? null : signedInAs;
  // The middleware took the computer's name out of the address and left it
  // in a cookie, which the server's render of this page does not read.
  const computerName = useSyncExternalStore(
    subscribeToNothing,
    () => computerNameFor(codeChallenge, document.cookie),
    () => null,
  );
  const [isAuthorizing, setIsAuthorizing] = useState(false);
  const [authorizeError, setAuthorizeError] = useState<string | null>(null);

  async function handleApprove() {
    setIsAuthorizing(true);
    setAuthorizeError(null);

    try {
      // Call the backend /oauth/authorize POST endpoint
      // Returns JSON with redirect_url that we use to redirect the user
      const response = await postOauthAuthorize({
        client_id: clientID!,
        redirect_uri: redirectURI!,
        scopes: requestedScopes,
        state: state!,
        response_type: responseType,
        code_challenge: codeChallenge!,
        code_challenge_method: codeChallengeMethod as "S256" | "plain",
      });

      if (response.status === 200 && response.data.redirect_url) {
        window.location.href = response.data.redirect_url;
      } else {
        setAuthorizeError("Authorization failed: no redirect URL received");
        setIsAuthorizing(false);
      }
    } catch (err) {
      console.error("Authorization error:", err);
      setAuthorizeError(
        err instanceof Error ? err.message : "Authorization failed",
      );
      setIsAuthorizing(false);
    }
  }

  async function handleDeny() {
    // appInfo loads only once the backend accepts redirectURI for this client
    if (!appInfo) return;
    setIsAuthorizing(true);
    setAuthorizeError(null);

    try {
      const response = await postOauthDenyAuthorization({
        client_id: clientID!,
        redirect_uri: redirectURI!,
        state: state!,
      });

      if (response.status === 200 && response.data.redirect_url) {
        window.location.href = response.data.redirect_url;
      } else {
        setAuthorizeError("Authorization denial failed");
        setIsAuthorizing(false);
      }
    } catch (err) {
      console.error("Authorization denial error:", err);
      setAuthorizeError(
        err instanceof Error ? err.message : "Authorization denial failed",
      );
      setIsAuthorizing(false);
    }
  }

  // Show error if missing required parameters
  if (missingParams.length > 0) {
    return (
      <div className="flex h-full min-h-[85vh] flex-col items-center justify-center py-10">
        <AuthCard title="Invalid Request">
          <ErrorCard
            context="request parameters"
            responseError={{
              message: `Missing required parameters: ${missingParams.join(", ")}`,
            }}
            hint="Please contact the administrator of the app that sent you here."
            isOurProblem={false}
          />
        </AuthCard>
      </div>
    );
  }

  // Show loading state
  if (isLoading) {
    return (
      <div className="flex h-full min-h-[85vh] flex-col items-center justify-center py-10">
        <AuthCard title="Loading...">
          <div className="flex flex-col items-center gap-4 py-8">
            <LoadingSpinner size="large" />
            <Text variant="body" tone="secondary" className="text-center">
              Loading application information...
            </Text>
          </div>
        </AuthCard>
      </div>
    );
  }

  // Unknown app or unregistered redirect_uri: never send the user to it
  if (error || !appInfo) {
    const status = error instanceof ApiError ? error.status : undefined;
    return (
      <div className="flex h-full min-h-[85vh] flex-col items-center justify-center py-10">
        <AuthCard title={appInfoErrorTitle(status)}>
          <ErrorCard
            context="application"
            responseError={
              error
                ? error
                : {
                    message:
                      "The application you're trying to authorize could not be found or is disabled.",
                  }
            }
            onRetry={refetch}
          />
        </AuthCard>
      </div>
    );
  }

  // Validate that requested scopes are allowed by the app
  const invalidScopes = requestedScopes.filter(
    (s) => !appInfo.scopes.includes(s),
  );

  if (invalidScopes.length > 0) {
    return (
      <div className="flex h-full min-h-[85vh] flex-col items-center justify-center py-10">
        <AuthCard title="Invalid Scopes">
          <ErrorCard
            context="scopes"
            responseError={{
              message: `The application is requesting scopes it is not authorized for: ${invalidScopes.join(", ")}`,
            }}
            hint="Please contact the administrator of the app that sent you here."
            isOurProblem={false}
          />
          {authorizeError && (
            <ErrorCard
              context="authorization"
              responseError={{ message: authorizeError }}
            />
          )}
          <Button
            variant="secondary"
            onClick={handleDeny}
            disabled={isAuthorizing}
            className="mt-4 w-full"
          >
            Return to Application
          </Button>
        </AuthCard>
      </div>
    );
  }

  if (connectsThisComputer(appInfo, requestedScopes, redirectURI!)) {
    return (
      <div className="flex h-full min-h-[85vh] flex-col items-center justify-center py-10">
        <ConnectThisComputer
          account={account}
          computerName={computerName}
          isWorking={isAuthorizing}
          error={authorizeError}
          onConnect={handleApprove}
          onCancel={handleDeny}
        />
      </div>
    );
  }

  return (
    <div className="flex h-full min-h-[85vh] flex-col items-center justify-center py-10">
      <AuthCard title="Authorize Application">
        <div className="flex w-full flex-col gap-6">
          {/* App info */}
          <div className="flex flex-col items-center text-center">
            {/* App logo */}
            <div className="mb-4 flex size-16 items-center justify-center overflow-hidden rounded-xl border bg-surface-hover">
              {appInfo.logo_url ? (
                // eslint-disable-next-line @next/next/no-img-element -- an OAuth app logo can come from any host, which next/image only loads from listed ones
                <img
                  src={appInfo.logo_url}
                  alt={`${appInfo.name} logo`}
                  className="h-full w-full object-cover"
                />
              ) : (
                <Icon icon={Image01Icon} tone="subtle" className="h-8 w-8" />
              )}
            </div>
            <Text variant="h4" className="mb-2">
              {appInfo.name}
            </Text>
            {appInfo.client_host && (
              <ClientIdentity
                host={appInfo.client_host}
                verified={!!appInfo.verified}
              />
            )}
            {appInfo.description && (
              <Text variant="body" tone="secondary">
                {appInfo.description}
              </Text>
            )}
          </div>

          {appInfo.self_registered && !appInfo.verified && (
            <UnreviewedAppNotice redirectURI={redirectURI!} />
          )}
          {appInfo.verified && staysOnThisDevice(redirectURI!) && (
            <LocalAppNotice appName={appInfo.name} redirectURI={redirectURI!} />
          )}

          {/* Permissions */}
          <div>
            <Text variant="body" weight="medium" className="mb-3">
              This application is requesting permission to:
            </Text>
            <ul className="space-y-2">
              {requestedScopes.map((scopeKey) => (
                <li key={scopeKey} className="flex items-start gap-3">
                  <Icon
                    icon={CheckmarkBadge01Icon}
                    tone="success"
                    className="mt-0.5"
                  />
                  <Text variant="body">
                    {SCOPE_DESCRIPTIONS[scopeKey as APIKeyPermission] ||
                      scopeKey}
                  </Text>
                </li>
              ))}
            </ul>
          </div>

          {/* Error message */}
          {authorizeError && (
            <ErrorCard
              context="authorization"
              responseError={{ message: authorizeError }}
            />
          )}

          {/* Action buttons */}
          <div className="flex flex-col gap-3">
            <Button
              variant="primary"
              onClick={handleApprove}
              disabled={isAuthorizing}
              textSize="body-md"
              className="w-full"
            >
              {isAuthorizing ? "Authorizing..." : "Authorize"}
            </Button>
            <Button
              variant="secondary"
              onClick={handleDeny}
              disabled={isAuthorizing}
              textSize="body-md"
              className="w-full"
            >
              Deny
            </Button>
          </div>

          {/* Warning */}
          <Text variant="small" tone="secondary" className="text-center">
            By authorizing, you allow this application to access your AutoGPT
            account with the permissions listed above.
          </Text>
        </div>
      </AuthCard>
    </div>
  );
}

// The cookie is written before the page loads and never by the page.
function subscribeToNothing() {
  return () => {};
}
