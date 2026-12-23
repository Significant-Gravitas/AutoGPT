"use client";

import { useOpenChatConnection } from "../../../../ChatConnectionContext";
import { useChatUsageOrganization } from "../../../../ChatUsageOrganizationContext";
import { useCopilotTenantScope } from "../../../../CopilotTenantScopeContext";
import { usePlanScope } from "@/services/org-team/usePlanScope";

import type { AIConnectionOffer } from "@/app/api/__generated__/models/aIConnectionOffer";
import { useOAuthConnect } from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/components/DetailView/useOAuthConnect";

import { useCopilotUIStore, type CopilotLlmModel } from "../../../../store";
import { isSelectable, offerToSelection, tiersAreDistinct } from "./helpers";
import { useChatConnections } from "./useChatConnections";

export function useConnectionPicker() {
  const tenantScope = useCopilotTenantScope();
  const chatOrganization = useChatUsageOrganization();
  const organizationId =
    chatOrganization === undefined
      ? tenantScope.organizationId
      : chatOrganization;
  const planScope = usePlanScope(organizationId);
  const openChat = useOpenChatConnection();
  const connections = useChatConnections(
    organizationId,
    openChat.authProvider,
    openChat.credentialId,
  );
  const { offers, choosable, active, tier } = connections;
  const setCopilotLlmAuth = useCopilotUIStore((s) => s.setCopilotLlmAuth);
  const setCopilotLlmModel = useCopilotUIStore((s) => s.setCopilotLlmModel);

  const { connect: connectChatGPT, isPending: isConnecting } = useOAuthConnect({
    provider: "codex",
    request: connections.request,
    onSuccess: () => {
      connections.refetch();
    },
  });

  function chooseConnection(offer: AIConnectionOffer) {
    if (!isSelectable(offer)) return;
    const selection = offerToSelection(offer);
    if (selection) setCopilotLlmAuth(selection);
  }

  function chooseTier(next: CopilotLlmModel) {
    // Pressing the tier already shown is no new choice: where Advanced is
    // locked, that Balanced only stands in for the one saved.
    if (next !== tier) setCopilotLlmModel(next);
  }

  return {
    offers,
    active,
    // A person picks a plan only for themselves, in their own organization.
    offersPlans: planScope === "personal",
    chooseConnection,
    tier,
    setTier: chooseTier,
    showTiers: tiersAreDistinct(active),
    // Whether there is a connection to choose *between*. Counts only what can
    // actually run: a locked offer is listed to explain an absence, so it adds
    // a row to the popover without adding a decision.
    hasConnectionChoice: choosable.length > 1,
    connectChatGPT,
    isConnecting,
    // A ChatGPT offer of any kind means the server has already had its say:
    // either it is linked, or it is locked behind a plan and connecting is not
    // the next step. Its absence is the one case where linking is what the
    // user is missing, and the picker is where they are asking about it.
    //
    // No offers at all is not that case. The picker has no popover to put the
    // row in then -- it collapses to a link to Settings, which is both where
    // the user has to go to fix a deployment with no routes at all and a way
    // in for every provider rather than this one.
    canConnectChatGPT:
      connections.isLoaded &&
      offers.length > 0 &&
      offers.every((offer) => offer.provider_family !== "openai"),
    isLoading: connections.isLoading,
    isError: connections.isError,
  };
}
