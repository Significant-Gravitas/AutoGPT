import { useRef } from "react";
import type { HomeFeed } from "@/app/api/__generated__/models/homeFeed";
import type { HomeTaskCard } from "@/app/api/__generated__/models/homeTaskCard";
import { ExpertsFunnelEvent } from "@/services/analytics/posthog-events";
import { trackFunnel } from "@/services/experts/experts-analytics";
import { cardEventProperties } from "./cardEvents";
import { viewIdOf } from "./helpers";

interface Args {
  /** The open cards' ids in Home's order (see openCardOrder). */
  order: string[];
  group: HomeFeed["tasks_group"];
}

/** Home's task card events: a card coming to the front, once a visit
 *  however often the person comes back to it, and Skip. */
export function useCardEvents({ order, group }: Args) {
  const reported = useRef(new Set<string>());

  return {
    cardShown(card: HomeTaskCard) {
      const id = viewIdOf(card);
      if (reported.current.has(id)) return;
      reported.current.add(id);
      trackFunnel(ExpertsFunnelEvent.HOME_TASK_CARD_SHOWN, {
        ...cardEventProperties(card, order, group),
        skipped: Boolean(card.skipped),
      });
    },
    cardSkipped(card: HomeTaskCard) {
      trackFunnel(
        ExpertsFunnelEvent.HOME_TASK_CARD_SKIPPED,
        cardEventProperties(card, order, group),
      );
    },
  };
}
