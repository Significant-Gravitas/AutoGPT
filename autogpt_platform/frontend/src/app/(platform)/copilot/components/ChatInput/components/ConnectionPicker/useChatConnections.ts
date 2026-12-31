"use client";

import { useGetV2ListChatConnections } from "@/app/api/__generated__/endpoints/chat/chat";
import { useOrgConnectionScope } from "@/services/credentials/useOrgConnectionScope";

import { useCopilotUIStore, type CopilotLlmModel } from "../../../../store";
import {
  isSelectable,
  lockedForLocalPC,
  matchesSelection,
  tierLock,
  visibleOffers,
} from "./helpers";

/**
 * The connections a chat in `organizationId` can run on, the live one, and
 * the tier a turn there runs at. An open chat keeps the connection it runs on
 * (`chatAuthProvider`), whatever is picked for new ones: each connection locks
 * Advanced by a plan of its own.
 */
export function useChatConnections(
  organizationId?: string | null,
  chatAuthProvider: string | null = null,
  chatCredentialId: string | null = null,
) {
  const scope = useOrgConnectionScope("connections", organizationId);
  const query = useGetV2ListChatConnections({
    request: scope.request,
    query: {
      queryKey: scope.queryKey,
      enabled: scope.ready,
      refetchOnWindowFocus: true,
      staleTime: 0,
    },
  });
  const copilotLlmAuth = useCopilotUIStore((s) => s.copilotLlmAuth);
  const chosenTier = useCopilotUIStore((s) => s.copilotLlmModel);

  const isNewLocalChat = useCopilotUIStore(
    (s) =>
      chatAuthProvider === null && s.newChatExecutionTarget?.kind === "local",
  );

  const isLoaded = query.data?.status === 200;
  const served = visibleOffers(
    query.data?.status === 200 ? query.data.data.offers : undefined,
  );
  const offers = isNewLocalChat ? served.map(lockedForLocalPC) : served;
  // Only ever consider what can actually run: a locked offer is listed to
  // explain itself, never to be landed on.
  const choosable = offers.filter(isSelectable);
  const onChatProvider = choosable.filter(
    (offer) => offer.auth_provider === chatAuthProvider,
  );
  const selected =
    onChatProvider.find((offer) => offer.credential_id === chatCredentialId) ??
    onChatProvider[0] ??
    choosable.find((offer) => matchesSelection(offer, copilotLlmAuth));

  // Nothing chosen yet, or the chosen connection is gone: show the one the
  // server marks default. Showing it is all this does -- writing it into the
  // store would turn "follow the server" into a standing choice, and the
  // store has no way back to null: a connection picked for one chat would
  // silently become the default for every later chat, a new default set in
  // Settings could never take over, and the create call would always name a
  // route, which makes the server skip its own default. Deciding where a chat
  // starts is the server's job, so an unmade choice stays unmade.
  const fallback = choosable.find((offer) => offer.is_default) ?? choosable[0];
  const active = selected ?? fallback;
  // The person's choice, or Balanced where the server locks Advanced. The
  // choice itself is kept: another organization's plan may include it.
  const tier: CopilotLlmModel = tierLock(active, "advanced")
    ? "standard"
    : chosenTier;

  return {
    offers,
    choosable,
    active,
    tier,
    // A saved Advanced may be locked here, which only the offers say. When they
    // can't be read, the server decides.
    isTierKnown: chosenTier !== "advanced" || (scope.ready && !query.isPending),
    request: scope.request,
    refetch: query.refetch,
    isLoaded,
    isLoading: query.isLoading,
    // React Query can retain the last successful offers while a background
    // refetch fails. Keep that usable snapshot visible; the error state is
    // only terminal when there is nothing to render.
    isError: query.isError && offers.length === 0,
  };
}
