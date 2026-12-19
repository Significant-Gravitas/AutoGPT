import {
  useGetV2GetSession,
  useGetV2ListChatLlmEndpoints,
} from "@/app/api/__generated__/endpoints/chat/chat";
import { useCopilotUIStore } from "../../../../store";
import {
  useLlmEndpointChoice,
  useLlmEndpointStore,
} from "../../../../llmEndpointStore";
import {
  currentEndpointValue,
  describeEndpointValue,
  fromEndpointValue,
} from "./helpers";

const FIVE_MINUTES_MS = 5 * 60 * 1000;

export function useLlmEndpointSelector(sessionId: string | null) {
  const endpointsQuery = useGetV2ListChatLlmEndpoints({
    query: { staleTime: FIVE_MINUTES_MS, retry: false },
  });
  // Same query the page already runs, so this reads its cache.
  const sessionQuery = useGetV2GetSession(sessionId ?? "", undefined, {
    query: {
      enabled: !!sessionId,
      refetchOnMount: false,
      refetchOnWindowFocus: false,
    },
  });
  const choice = useLlmEndpointChoice(sessionId);
  const choose = useLlmEndpointStore((state) => state.choose);
  const newChatAuth = useCopilotUIStore((s) => s.copilotLlmAuth);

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
  // fine, the backend translates for them.
  const isUnsupportedChat = sessionId
    ? (metadata?.llm_auth_provider ?? "platform") !== "platform"
    : newChatAuth !== null && newChatAuth.authProvider !== "platform";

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
    choose(sessionId, fromEndpointValue(next));
  }

  return {
    endpoints,
    isVisible: endpoints.length > 0 && !isUnsupportedChat,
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
