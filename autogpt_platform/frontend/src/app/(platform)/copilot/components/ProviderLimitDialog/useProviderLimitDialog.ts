"use client";

import { useOrgConnectionScope } from "@/services/credentials/useOrgConnectionScope";
import { useCopilotTenantScope } from "../../CopilotTenantScopeContext";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { useReadEveryRender } from "@/hooks/useReadEveryRender";
import { useQueryClient } from "@tanstack/react-query";

import {
  getGetV2GetSessionQueryKey,
  getGetV2ListChatConnectionsQueryKey,
  type getV2GetSessionResponse,
  useGetV2ListChatConnections,
  usePutV2ChangeTheConnectionAnExistingChatRunsOn,
} from "@/app/api/__generated__/endpoints/chat/chat";
import type { AIConnectionOffer } from "@/app/api/__generated__/models/aIConnectionOffer";
import { toast } from "@/components/molecules/Toast/use-toast";

import type { ProviderFailure } from "../../providerFailure";
import { alternativeConnection, formatResetHint } from "./helpers";

interface Args {
  failure: ProviderFailure | null;
  sessionId: string | null;
  onDismiss: () => void;
  /** Narrows which connections may be offered; any of them by default. */
  eligible?: (offer: AIConnectionOffer) => boolean;
}

export function useProviderLimitDialog({
  failure,
  sessionId,
  onDismiss,
  eligible,
}: Args) {
  const queryClient = useQueryClient();
  const scope = useCopilotTenantScope();

  const connectionsScope = useOrgConnectionScope(
    "connections",
    scope.organizationId,
  );
  const connectionsQuery = useGetV2ListChatConnections({
    request: connectionsScope.request,
    query: {
      queryKey: connectionsScope.queryKey,
      enabled: connectionsScope.ready && Boolean(failure),
    },
  });
  const offers =
    connectionsQuery.data?.status === 200
      ? connectionsQuery.data.data.offers
      : undefined;

  // "There is no other connection" is a claim about the account, and while the
  // list is still loading -- or failed to load -- we do not know that. Saying
  // it anyway tells a user with a perfectly good second connection that they
  // have none, at the moment they most need it.
  const isLoadingOffers = connectionsQuery.isLoading;
  const failedToLoadOffers =
    connectionsQuery.isError ||
    (connectionsQuery.data !== undefined &&
      connectionsQuery.data.status !== 200);
  // Read on every render: the session may arrive after the first one.
  const chatMetadata = useReadEveryRender(() => {
    if (!failure) return undefined;
    return queryClient
      .getQueriesData<getV2GetSessionResponse>({
        queryKey: getGetV2GetSessionQueryKey(sessionId ?? ""),
      })
      .map(([, response]) =>
        response?.status === 200 ? response.data.metadata : undefined,
      )
      .find(Boolean);
  });
  const alternative = alternativeConnection(
    eligible ? offers?.filter(eligible) : offers,
    failure,
    {
      onLocalPC: chatMetadata?.execution_target?.kind === "local",
      inBuilder: Boolean(chatMetadata?.builder_graph_id),
    },
  );

  const { mutateAsync: changeConnection, isPending: isSwitching } =
    usePutV2ChangeTheConnectionAnExistingChatRunsOn({
      request: getTenantRequestInit(scope.organizationId, scope.teamId),
      mutation: {
        onSuccess: async () => {
          // What follows the switch is the caller's: the limit dialog leaves
          // the refused message in the composer for the user to resend, and
          // the Paused card picks its task up, as its button said it would.
          // The switch itself only ever comes from the user's click, since
          // moving the bill is their call.
          await Promise.all([
            queryClient.invalidateQueries({
              queryKey: getGetV2ListChatConnectionsQueryKey(),
            }),
            queryClient.invalidateQueries({
              queryKey: getGetV2GetSessionQueryKey(sessionId ?? ""),
            }),
          ]);
          onDismiss();
        },
        onError: () => {
          toast({
            variant: "destructive",
            title: "Could not switch connection",
            description:
              "This chat is still on the connection it was. Try again, or pick one in Settings.",
          });
        },
      },
    });

  async function continueHere() {
    if (!sessionId || !alternative) return;
    try {
      await changeConnection({
        sessionId,
        data: {
          llm_auth_provider: alternative.auth_provider,
          llm_credential_id: alternative.credential_id,
        },
      });
    } catch {
      // React Query's onError handler above owns the user-facing failure.
      // Consume mutateAsync's rejection so a button click does not become an
      // unhandled promise rejection as well.
    }
  }

  // Relative to the clock, so read on every render rather than cached.
  const resetHint = useReadEveryRender(() =>
    formatResetHint(failure?.resetsAt ?? null),
  );

  return {
    alternative,
    isLoadingOffers,
    failedToLoadOffers,
    retryOffers: () => void connectionsQuery.refetch(),
    continueHere,
    isSwitching,
    resetHint,
  };
}
