import {
  getGetV2GetSessionQueryKey,
  useGetV2GetSession,
  useGetV2ListChatLlmEndpoints,
  useGetV2ListChatTransports,
} from "@/app/api/__generated__/endpoints/chat/chat";
import { getTeamScopedQueryKey } from "@/components/contextual/TeamPicker/helpers";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { useOrgConnectionScope } from "@/services/credentials/useOrgConnectionScope";
import { useOrgTeamStore } from "@/services/org-team/store";
import { useEffect } from "react";
import { useCopilotTenantScope } from "../../../../CopilotTenantScopeContext";
import { resolveCopilotLLMAuthSelection } from "../../../../helpers/copilotLlmAuth";
import { useCopilotUIStore } from "../../../../store";
import {
  useLlmEndpointChoice,
  useLlmEndpointStore,
} from "../../../../llmEndpointStore";
import { useChatRequestScope } from "../../../../useChatRequestScope";
import {
  isOnboardingInterviewSession,
  isRememberedInterviewSession,
} from "../../../../components/ChatMessagesContainer/InterviewSurfaceContext";
import {
  currentEndpointValue,
  describeEndpointValue,
  fromEndpointValue,
} from "./helpers";

const FIVE_MINUTES_MS = 5 * 60 * 1000;

export function useLlmEndpointSelector(sessionId: string | null) {
  const tenantScope = useCopilotTenantScope();
  const orgReady = useOrgTeamStore((state) => state.isLoaded);
  const scopeReady = orgReady || tenantScope.organizationId !== null;
  const endpointsQuery = useGetV2ListChatLlmEndpoints({
    query: {
      staleTime: FIVE_MINUTES_MS,
      retry: false,
      enabled: scopeReady,
    },
  });
  // The page's own read of the chat, from its cache: fetched here too, it
  // would be retried and refused on this hook's terms, not the page's.
  const pageScope = useChatRequestScope();
  const sessionQuery = useGetV2GetSession(sessionId ?? "", undefined, {
    query: {
      enabled: false,
      queryKey: getTeamScopedQueryKey(
        getGetV2GetSessionQueryKey(sessionId ?? ""),
        pageScope.requestOrganizationId,
        pageScope.requestTeamId,
      ),
    },
  });
  const choice = useLlmEndpointChoice(sessionId);
  const choose = useLlmEndpointStore((state) => state.choose);
  const discard = useLlmEndpointStore((state) => state.discard);
  const newChatAuth = useCopilotUIStore((s) => s.copilotLlmAuth);
  // Same query the page runs to create the chat (it shares the cache).
  const transportsScope = useOrgConnectionScope(
    "transports",
    tenantScope.organizationId,
  );
  const transportQuery = useGetV2ListChatTransports({
    request: transportsScope.request,
    query: {
      queryKey: transportsScope.queryKey,
      enabled: transportsScope.ready && !sessionId,
      refetchOnWindowFocus: false,
    },
  });

  const endpoints =
    endpointsQuery.data?.status === 200
      ? endpointsQuery.data.data.endpoints
      : [];
  const metadata =
    sessionQuery.data?.status === 200
      ? sessionQuery.data.data.metadata
      : undefined;

  // The server turns down chats on a linked account (Codex, Microsoft 365):
  // an endpoint only replaces the platform's own model. Local PC chats are
  // fine, the backend translates for them. A new chat with no pick of its
  // own starts on the server's default connection, so that is the one that
  // counts, resolved as creating the chat will resolve it.
  const newChatTransports =
    transportQuery.data?.status === 200
      ? transportQuery.data.data.transports
      : undefined;
  const newChatConnection = resolveCopilotLLMAuthSelection(
    newChatTransports,
    newChatAuth,
  );
  const isInterview =
    !!sessionId &&
    (isOnboardingInterviewSession(metadata) ||
      isRememberedInterviewSession(sessionId));
  // A team's expert keeps the platform's model too.
  const isUnsupportedChat = sessionId
    ? (metadata?.llm_auth_provider ?? "platform") !== "platform" ||
      isInterview ||
      !!metadata?.team_expert
    : newChatConnection !== null &&
      newChatConnection.authProvider !== "platform";

  // The connection is the owner's to choose, and a participant's pick would
  // be refused on every send. The owner is unknown until the chat loads.
  const userId = useAuthStore((state) => state.user?.id);
  const ownerId =
    sessionQuery.data?.status === 200
      ? sessionQuery.data.data.user_id
      : undefined;
  const isParticipant =
    !!sessionId && !!userId && !!ownerId && ownerId !== userId;

  // A pick staged for a connection that cannot use it would be sent, and
  // refused, on every attempt, with the picker gone and no way to undo it.
  // Interviews refuse a new endpoint the same way.
  useEffect(() => {
    if ((isUnsupportedChat || isParticipant) && choice?.endpointId) {
      discard(sessionId);
    }
  }, [
    isUnsupportedChat,
    isParticipant,
    choice?.endpointId,
    sessionId,
    discard,
  ]);

  // Once the chat's saved metadata says what was picked, the server has it:
  // keeping the pick would re-send it on every later send, and show it over a
  // change made from another tab.
  const savedEndpointId = metadata?.llm_endpoint_id ?? null;
  const savedModel = metadata?.llm_endpoint_model ?? null;
  useEffect(() => {
    if (!choice || !metadata) return;
    if (choice.endpointId === savedEndpointId && choice.model === savedModel) {
      discard(sessionId);
    }
  }, [choice, metadata, savedEndpointId, savedModel, sessionId, discard]);

  const value = currentEndpointValue(
    choice,
    {
      endpointId: metadata?.llm_endpoint_id,
      model: metadata?.llm_endpoint_model,
    },
    endpoints,
  );

  function selectValue(next: string) {
    if (next === value) return;
    if (isInterview && next !== "") return;
    choose(sessionId, fromEndpointValue(next));
  }

  // With every endpoint removed, a chat still set to one stops with an
  // "unavailable" error: keep the picker, with Default, so it can be reset.
  const hasEndpointToLeave = value !== "" || !!metadata?.llm_endpoint_id;

  return {
    endpoints: isInterview ? [] : endpoints,
    isVisible: isInterview
      ? hasEndpointToLeave
      : (endpoints.length > 0 || hasEndpointToLeave) &&
        !isUnsupportedChat &&
        !isParticipant,
    value,
    label: describeEndpointValue(value, endpoints),
    isDefault: value === "",
    selectValue,
  };
}

/** For the composer, which only makes room for the picker when it shows. */
export function useIsLlmEndpointSelectorVisible(sessionId: string | null) {
  return useLlmEndpointSelector(sessionId).isVisible;
}
