import { useRef } from "react";
import type { HomeFeedTasksGroup } from "@/app/api/__generated__/models/homeFeedTasksGroup";
import type { HomeTaskCard } from "@/app/api/__generated__/models/homeTaskCard";
import { ExpertsFunnelEvent } from "@/services/analytics/posthog-events";
import { trackFunnel } from "@/services/experts/experts-analytics";
import type { HomeTaskCardPlace } from "../HomeTasks/handlerTypes";
import { cardEventProperties } from "./cardEvents";
import { viewIdOf } from "./helpers";

/** Home's task card events: a card coming to the front, once a visit
 *  however often the person comes back to it, and Skip. Like every task
 *  event, none without a tasks group (the feed names it). */
export function useCardEvents(group: HomeFeedTasksGroup | undefined) {
  const reported = useRef(new Set<string>());

  return {
    cardShown(card: HomeTaskCard, place: HomeTaskCardPlace) {
      const id = viewIdOf(card);
      if (!group || reported.current.has(id)) return;
      reported.current.add(id);
      trackFunnel(ExpertsFunnelEvent.HOME_TASK_CARD_SHOWN, {
        ...cardEventProperties(card, place, group),
        skipped: Boolean(card.skipped),
      });
    },
    cardSkipped(card: HomeTaskCard, place: HomeTaskCardPlace) {
      if (!group) return;
      trackFunnel(
        ExpertsFunnelEvent.HOME_TASK_CARD_SKIPPED,
        cardEventProperties(card, place, group),
      );
    },
  };
}
