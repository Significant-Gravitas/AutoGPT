import { useGetV2ListChatConnections } from "@/app/api/__generated__/endpoints/chat/chat";
import { okData } from "@/app/api/helpers";
import { useOrgConnectionScope } from "@/services/credentials/useOrgConnectionScope";
import { useOrgWork } from "@/services/org-team/useOrgWork";

import {
  isLinkedAccount,
  isSelectable,
  matchesSelection,
} from "../../copilot/components/ChatInput/components/ConnectionPicker/helpers";
import { useCopilotUIStore } from "../../copilot/store";

// Whether a chat can start in an organization, for a button that starts one.
// As useOrgWork, but for one case: the server lets a chat on the person's own
// AI connection through without a plan, though not once the plan has ended. With
// `enabled` off it doesn't ask for the connection, and answers as useOrgWork.
export function useChatWork(
  organizationID?: string | null,
  { enabled = true } = {},
) {
  const { stoppedPlan, offReason } = useOrgWork(organizationID);
  const isMissing =
    enabled && stoppedPlan !== null && stoppedPlan.state !== "ended";
  const scope = useOrgConnectionScope("connections", organizationID);
  const picked = useCopilotUIStore((state) => state.copilotLlmAuth);
  const { data, isFetched, failureCount } = useGetV2ListChatConnections({
    request: scope.request,
    query: {
      queryKey: scope.queryKey,
      enabled: isMissing && scope.ready,
      select: okData,
    },
  });

  const choosable = data?.offers.filter(isSelectable);
  const next =
    choosable?.find((offer) => matchesSelection(offer, picked)) ??
    choosable?.find((offer) => offer.is_default) ??
    choosable?.[0];
  const isOwn = next !== undefined && isLinkedAccount(next);
  // With the plan missing, the person's connection decides. Which one it would
  // run on isn't known yet, or can't be read: nothing is off.
  const isOff = !isMissing || (data !== undefined && !isOwn);

  return {
    offReason: isOff ? offReason : null,
    // Not through one failed try after another: by then nothing is known.
    isLoading: isMissing && !isFetched && failureCount === 0,
  };
}
