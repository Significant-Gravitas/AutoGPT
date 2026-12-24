import { useOrgConnectionScope } from "@/services/credentials/useOrgConnectionScope";
import {
  useGetV1ListCredentials,
  useGetV1ListProviders,
} from "@/app/api/__generated__/endpoints/integrations/integrations";
import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";
import { filterSystemCredentials } from "@/components/contextual/CredentialsInput/helpers";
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
import { serviceKey } from "@/components/contextual/IntegrationsPanel/helpers";
import { useDebouncedValue } from "@/hooks/useDebouncedValue";
import { useEffect, useState } from "react";

export type ServiceFilter = "all" | "connected" | "available";

export const SERVICE_FILTERS: readonly {
  value: ServiceFilter;
  label: string;
}[] = [
  { value: "all", label: "All" },
  { value: "connected", label: "Connected" },
  { value: "available", label: "Not connected" },
];

interface Args {
  open: boolean;
  /** Skip the picker and open straight on this provider's connect step. */
  initialProviderId?: string | null;
  onConnected: (credential: CredentialsMetaResponse) => void;
}

export function useExpertConnectServiceDialog({
  open,
  initialProviderId,
  onConnected,
}: Args) {
  const [query, setQuery] = useState("");
  const debouncedQuery = useDebouncedValue(query, 250);
  const [filter, setFilter] = useState<ServiceFilter>("all");
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [selectedMethod, setSelectedMethod] = useState<AuthMethod | null>(null);
  const [direction, setDirection] = useState<1 | -1>(1);
  const [nativeOverride, setNativeOverride] = useState<boolean | null>(null);

  const providersQuery = useGetV1ListProviders({
    query: {
      enabled: open,
      select: (response) => (response.status === 200 ? response.data : []),
    },
  });
  const credentialsScope = useOrgConnectionScope("credentials");
  const credentialsQuery = useGetV1ListCredentials({
    request: credentialsScope.request,
    query: {
      queryKey: credentialsScope.queryKey,
      enabled: credentialsScope.ready && open,
      select: (response) => (response.status === 200 ? response.data : []),
    },
  });

  useEffect(() => {
    if (!open) {
      setQuery("");
      setFilter("all");
      setSelectedId(null);
      setSelectedMethod(null);
      setNativeOverride(null);
      return;
    }
    if (initialProviderId) {
      setDirection(1);
      setSelectedId(initialProviderId);
      setSelectedMethod(null);
      setNativeOverride(null);
    }
  }, [open, initialProviderId]);

  const allProviders = toConnectableProviders(providersQuery.data ?? []);
  const credentials = filterSystemCredentials(credentialsQuery.data ?? []);
  const connectedServices = new Set(credentials.map(serviceKey));
  const providers = filterConnectableProviders(
    allProviders,
    debouncedQuery,
  ).filter((provider) => {
    if (filter === "all") return true;
    const isConnected = connectedServices.has(provider.serviceId);
    return filter === "connected" ? isConnected : !isConnected;
  });
  const selectedProvider: ConnectableProvider | null = selectedId
    ? (allProviders.find((provider) => provider.id === selectedId) ?? null)
    : null;
  const showNative =
    nativeOverride ??
    (selectedProvider
      ? opensOnNativeMethods(true, selectedProvider.supportedAuthTypes.length)
      : false);
  const isMcpStep = Boolean(selectedProvider?.mcpServer) && !showNative;

  function handleSuccess(credential?: CredentialsMetaResponse) {
    setDirection(-1);
    setSelectedId(null);
    setSelectedMethod(null);
    setNativeOverride(null);
    if (credential) onConnected(credential);
  }

  const oauth = useOAuthConnect({
    provider: selectedProvider?.id ?? "",
    onSuccess: handleSuccess,
  });
  const apiKey = useApiKeyConnectForm({
    provider: selectedProvider?.id ?? "",
    onSuccess: handleSuccess,
  });

  function handleSelect(providerId: string) {
    setDirection(1);
    setSelectedId(providerId);
    setSelectedMethod(null);
    setNativeOverride(null);
    apiKey.form.reset();
  }

  function handleBackToList() {
    setDirection(-1);
    setSelectedId(null);
    setSelectedMethod(null);
    setNativeOverride(null);
  }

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
    filter,
    setFilter,
    providers,
    isLoading: providersQuery.isLoading,
    isError: providersQuery.isError,
    refetch: providersQuery.refetch,
    selectedProvider,
    direction,
    connectedServices,
    selectedMethod,
    setSelectedMethod,
    showNative,
    setShowNative: setNativeOverride,
    isMcpStep,
    apiKeyForm: apiKey.form,
    handleApiKeySubmit: apiKey.handleSubmit,
    showContinue:
      !isMcpStep &&
      (!selectedMethod ||
        selectedMethod === AuthType.oauth2 ||
        selectedMethod === AuthType.api_key),
    isContinueDisabled:
      !selectedMethod ||
      (selectedMethod === AuthType.api_key && !apiKey.form.formState.isValid),
    isConnecting: oauth.isPending || apiKey.isPending,
    oauthServer: oauth.server,
    handleSelect,
    handleBackToList,
    handleContinue,
    handleSuccess,
  };
}
