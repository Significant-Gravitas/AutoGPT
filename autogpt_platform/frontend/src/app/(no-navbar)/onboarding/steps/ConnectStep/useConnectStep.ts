"use client";

import { useOrgConnectionScope } from "@/services/credentials/useOrgConnectionScope";

import {
  getGetV2ListChatConnectionsQueryKey,
  useGetV2ListChatConnections,
} from "@/app/api/__generated__/endpoints/chat/chat";
import { useQueryClient } from "@tanstack/react-query";
import { isProviderLinked } from "@/components/contextual/IntegrationsPanel/components/AIConnectionsSection/helpers";
import { useOAuthConnect } from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/components/DetailView/useOAuthConnect";

import { useOnboardingWizardStore } from "../../store";

export function useConnectStep() {
  const nextStep = useOnboardingWizardStore((s) => s.nextStep);
  const queryClient = useQueryClient();

  const connectionsScope = useOrgConnectionScope("connections");
  const connectionsQuery = useGetV2ListChatConnections({
    request: connectionsScope.request,
    query: {
      queryKey: connectionsScope.queryKey,
      enabled: connectionsScope.ready,
      refetchOnWindowFocus: false,
    },
  });
  const offers =
    connectionsQuery.data?.status === 200
      ? connectionsQuery.data.data.offers
      : undefined;

  function finishConnection() {
    void queryClient.invalidateQueries({
      queryKey: getGetV2ListChatConnectionsQueryKey(),
    });
  }

  const { connect, isPending } = useOAuthConnect({
    provider: "codex",
    onSuccess: finishConnection,
  });

  return {
    connect,
    finishConnection,
    isConnecting: isPending,
    skip: nextStep,
    isChatGPTLinked: isProviderLinked(offers, "codex"),
    isMicrosoftLinked: isProviderLinked(offers, "microsoft_365_copilot"),
  };
}
