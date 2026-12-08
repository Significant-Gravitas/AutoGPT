"use client";

import {
  useGetBrainDumpRecommendedProviders,
  useGetOnboardingDetectedTools,
} from "@/app/api/__generated__/endpoints/brain-dump/brain-dump";
import {
  useGetV1ListCredentials,
  useGetV1ListProviders,
} from "@/app/api/__generated__/endpoints/integrations/integrations";
import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";
import { useApiKeyConnectForm } from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/components/DetailView/useApiKeyConnectForm";
import { useOAuthConnect } from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/components/DetailView/useOAuthConnect";
import {
  AuthType,
  filterConnectableProviders,
  opensOnNativeMethods,
  toConnectableProviders,
  type AuthMethod,
  type ConnectableProvider,
} from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/helpers";
import { useDebouncedValue } from "@/hooks/useDebouncedValue";
import { useEffect, useRef, useState } from "react";
import {
  resolveConnectAuthMethod,
  trackConnectToolsCompleted,
  trackConnectToolsConnected,
  trackConnectToolsProviderSelected,
  trackConnectToolsShown,
  type ConnectToolsAuthMethod,
  type ConnectToolsCompletionAction,
  type ConnectToolsOrigin,
  type ConnectToolsSurface,
} from "./connectToolsTracking";
import {
  fallbackProviders,
  findConnectableProvider,
  firstMentionOfEachProvider,
  isProviderConnected,
  mailProviderLabel,
  shouldPreferMcp,
} from "./helpers";

const POLL_INTERVAL_MS = 2_500;
// ~1 minute of polling; a job the backend never finished (process restart
// mid-run) must not keep this dialog requesting forever.
const MAX_POLLS = 24;
// ~20 seconds of polling for inbox discovery right after AccessStep connects
// Gmail or Outlook.
const MAX_DETECTED_TOOLS_POLLS = 8;

interface SessionConnection {
  providerId: string;
  origin: ConnectToolsOrigin;
}

export function useConnectToolsPanel({
  surface = "tour_dialog",
}: {
  surface?: ConnectToolsSurface;
} = {}) {
  const [query, setQuery] = useState("");
  const debouncedQuery = useDebouncedValue(query, 250);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [showNative, setShowNative] = useState(true);
  const [direction, setDirection] = useState<1 | -1>(1);
  const [selectedMethod, setSelectedMethod] = useState<AuthMethod | null>(null);
  const [connectedInSessionCount, setConnectedInSessionCount] = useState(0);

  const selectedOriginRef = useRef<ConnectToolsOrigin>("search");
  const sessionConnectionsRef = useRef<SessionConnection[]>([]);
  const hasFiredShownRef = useRef(false);
  const hasFiredCompletedRef = useRef(false);

  const providersQuery = useGetV1ListProviders({
    query: {
      select: (response) => (response.status === 200 ? response.data : []),
    },
  });

  // Connected state per provider; the OAuth and API-key flows invalidate
  // this query on success, so freshly connected rows flip immediately.
  const credentialsQuery = useGetV1ListCredentials({
    query: {
      select: (response) => (response.status === 200 ? response.data : []),
    },
  });

  const recommendedQuery = useGetBrainDumpRecommendedProviders({
    query: {
      refetchInterval: (q) => {
        const response = q.state.data;
        if (response && (response.status !== 200 || response.data.ready)) {
          return false;
        }
        // A failed request never reaches `data` — it rejects — so the
        // budget counts errors too; otherwise a 404 or a 500 would poll
        // for as long as the dialog stays open.
        const attempts = q.state.dataUpdateCount + q.state.errorUpdateCount;
        return attempts > MAX_POLLS ? false : POLL_INTERVAL_MS;
      },
    },
  });

  const detectedToolsQuery = useGetOnboardingDetectedTools({
    query: {
      staleTime: 60_000,
      retry: false,
      refetchInterval: (q) => {
        const response = q.state.data;
        if (response && (response.status !== 200 || response.data.ready)) {
          return false;
        }
        const attempts = q.state.dataUpdateCount + q.state.errorUpdateCount;
        return attempts > MAX_DETECTED_TOOLS_POLLS ? false : POLL_INTERVAL_MS;
      },
      select: (response) => (response.status === 200 ? response.data : null),
    },
  });

  const detectedReady = Boolean(detectedToolsQuery.data?.ready);
  const prevDetectedReadyRef = useRef<boolean | null>(null);
  const refetchRecommended = recommendedQuery.refetch;
  useEffect(() => {
    const prev = prevDetectedReadyRef.current;
    prevDetectedReadyRef.current = detectedReady;
    if (prev === false && detectedReady) {
      void refetchRecommended();
    }
  }, [detectedReady, refetchRecommended]);

  // Include native providers and hosted MCP servers (which connect in 1 click
  // via OAuth or bearer token); exclude local MCP servers that require CLI setup.
  const allProviders = toConnectableProviders(
    (providersQuery.data ?? []).filter(
      (provider) =>
        !provider.mcp_server ||
        provider.mcp_server.connection_mode === "hosted",
    ),
  );
  const credentials = credentialsQuery.data ?? [];
  const connectedProviders = new Set(
    allProviders
      .filter((provider) => isProviderConnected(provider, credentials))
      .map((provider) => provider.id),
  );
  const providers = filterConnectableProviders(allProviders, debouncedQuery);
  const selectedProvider: ConnectableProvider | null = selectedId
    ? (allProviders.find((provider) => provider.id === selectedId) ?? null)
    : null;
  const isShowingMcpPanel = Boolean(selectedProvider?.mcpServer && !showNative);

  const recommendations =
    recommendedQuery.data?.status === 200
      ? (recommendedQuery.data.data.providers ?? [])
      : [];
  const dedupedRecommendations = firstMentionOfEachProvider(recommendations);
  const seenPrimaryIds = new Set<string>();
  const conversationProviders: ConnectableProvider[] = [];
  const inboxProviders: ConnectableProvider[] = [];

  for (const recommendation of dedupedRecommendations) {
    const provider = findConnectableProvider(
      allProviders,
      recommendation.provider,
    );
    if (!provider) continue;
    const withReason: ConnectableProvider = {
      ...provider,
      description: recommendation.reason || provider.description,
    };
    if (recommendation.source === "inbox") {
      if (
        !seenPrimaryIds.has(provider.id) &&
        !inboxProviders.some((item) => item.id === provider.id)
      ) {
        inboxProviders.push(withReason);
      }
      continue;
    }
    if (!seenPrimaryIds.has(provider.id)) {
      seenPrimaryIds.add(provider.id);
      conversationProviders.push(withReason);
    }
  }
  const filteredInboxProviders = inboxProviders.filter(
    (provider) => !seenPrimaryIds.has(provider.id),
  );

  // Only fall back once the job has actually answered — `ready`, a status
  // it will not recover from. Filling the section
  // while it is still running would swap the generic picks out from under
  // the user the moment the real ones land.
  const isJobDone =
    recommendedQuery.isError ||
    (recommendedQuery.data !== undefined &&
      (recommendedQuery.data.status !== 200 ||
        recommendedQuery.data.data.ready));
  const isPersonalized = conversationProviders.length > 0;
  const recommendedProviders = isPersonalized
    ? conversationProviders
    : filteredInboxProviders.length > 0
      ? []
      : isJobDone
        ? fallbackProviders(allProviders)
        : [];
  const mailProvider = detectedToolsQuery.data?.mail_provider ?? null;
  const inboxSourceLabel = mailProviderLabel(mailProvider);

  useEffect(() => {
    if (hasFiredShownRef.current) return;
    if (providersQuery.isLoading || !isJobDone) return;
    hasFiredShownRef.current = true;
    trackConnectToolsShown({
      surface,
      conversationPickCount: conversationProviders.length,
      inboxPickCount: filteredInboxProviders.length,
      alreadyConnectedCount: connectedProviders.size,
      mailProvider,
    });
  }, [
    providersQuery.isLoading,
    isJobDone,
    surface,
    conversationProviders.length,
    filteredInboxProviders.length,
    connectedProviders.size,
    mailProvider,
  ]);

  function handleSelect(
    providerId: string,
    origin: ConnectToolsOrigin = "search",
  ) {
    const provider = allProviders.find((item) => item.id === providerId);
    selectedOriginRef.current = origin;
    setDirection(1);
    setSelectedId(providerId);
    setSelectedMethod(null);
    setShowNative(
      provider
        ? opensOnNativeMethods(
            shouldPreferMcp(provider),
            provider.supportedAuthTypes.length,
          )
        : true,
    );
    apiKey.form.reset();

    if (provider) {
      trackConnectToolsProviderSelected({
        surface,
        providerId: provider.id,
        serviceId: provider.serviceId,
        origin,
        isMcp: Boolean(provider.mcpServer && shouldPreferMcp(provider)),
        alreadyConnected: connectedProviders.has(provider.id),
      });
    }
  }

  function handleBackToList() {
    setDirection(-1);
    setSelectedId(null);
    setSelectedMethod(null);
  }

  function recordConnection(
    authMethod: ConnectToolsAuthMethod,
    isMcp: boolean,
  ) {
    if (!selectedProvider) return;
    const origin = selectedOriginRef.current;
    const nextConnections = [
      ...sessionConnectionsRef.current,
      { providerId: selectedProvider.id, origin },
    ];
    sessionConnectionsRef.current = nextConnections;
    setConnectedInSessionCount(nextConnections.length);
    trackConnectToolsConnected({
      surface,
      providerId: selectedProvider.id,
      serviceId: selectedProvider.serviceId,
      origin,
      authMethod,
      isMcp,
      connectedCountInSession: nextConnections.length,
    });
  }

  function handleInlineConnectSuccess(credential?: CredentialsMetaResponse) {
    const authMethod = resolveConnectAuthMethod({
      isMcpPanel: isShowingMcpPanel,
      credential,
      selectedMethod,
      mcpAuthMethods: selectedProvider?.mcpServer?.auth_methods,
    });
    recordConnection(authMethod, isShowingMcpPanel);
    handleBackToList();
  }

  function trackCompletion(action: ConnectToolsCompletionAction) {
    if (hasFiredCompletedRef.current) return;
    hasFiredCompletedRef.current = true;
    const connections = sessionConnectionsRef.current;
    trackConnectToolsCompleted({
      surface,
      action,
      connectedCountInSession: connections.length,
      connectedFromInboxCount: connections.filter(
        (item) => item.origin === "inbox_chip",
      ).length,
      connectedFromConversationCount: connections.filter(
        (item) => item.origin === "conversation_pick",
      ).length,
      connectedFromSearchCount: connections.filter(
        (item) =>
          item.origin === "search" || item.origin === "popular_fallback",
      ).length,
      // An inbox chip's tool was read from the mailbox, so it is counted
      // above but never named.
      connectedProviders: Array.from(
        new Set(
          connections
            .filter((item) => item.origin !== "inbox_chip")
            .map((item) => item.providerId),
        ),
      ),
      inboxPickCount: filteredInboxProviders.length,
      conversationPickCount: conversationProviders.length,
    });
  }

  // Completing a connection (OAuth or the API-key form) lands back on the
  // list so more tools can be wired up without leaving the dialog.
  const oauth = useOAuthConnect({
    provider:
      selectedProvider?.authProviderByType?.[AuthType.oauth2] ??
      selectedProvider?.id ??
      "",
    onSuccess: () => {
      recordConnection("oauth2", false);
      handleBackToList();
    },
  });
  const apiKey = useApiKeyConnectForm({
    provider:
      selectedProvider?.authProviderByType?.[AuthType.api_key] ??
      selectedProvider?.id ??
      "",
    onSuccess: () => {
      recordConnection("api_key", false);
      handleBackToList();
    },
  });

  function handleContinue() {
    if (selectedMethod === AuthType.oauth2) {
      oauth.connect();
      return;
    }
    if (selectedMethod === AuthType.api_key) {
      apiKey.form.handleSubmit(apiKey.handleSubmit)();
    }
  }

  return {
    query,
    setQuery,
    providers,
    recommendedProviders,
    inboxProviders: filteredInboxProviders,
    inboxSourceLabel,
    isPersonalized,
    isLoading: providersQuery.isLoading,
    isError: providersQuery.isError,
    error: providersQuery.error,
    refetch: providersQuery.refetch,
    selectedProvider,
    direction,
    connectedProviders,
    connectedInSessionCount,
    selectedMethod,
    setSelectedMethod,
    apiKeyForm: apiKey.form,
    handleApiKeySubmit: apiKey.handleSubmit,
    mcpSignIn: selectedProvider?.mcpServer
      ? {
          showNative,
          onShowNativeChange: setShowNative,
          onBack: handleBackToList,
        }
      : undefined,
    isShowingMcpPanel,
    // The footer's Continue drives OAuth and the API-key form; the
    // remaining methods only show an unsupported notice.
    showContinue:
      !isShowingMcpPanel &&
      (!selectedMethod ||
        selectedMethod === AuthType.oauth2 ||
        selectedMethod === AuthType.api_key),
    isContinueDisabled:
      !selectedMethod ||
      (selectedMethod === AuthType.api_key && !apiKey.form.formState.isValid),
    isConnecting: oauth.isPending || apiKey.isPending,
    handleSelect,
    handleBackToList,
    handleInlineConnectSuccess,
    handleContinue,
    trackCompletion,
  };
}
