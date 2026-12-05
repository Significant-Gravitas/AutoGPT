import type { HomeFeed } from "@/app/api/__generated__/models/homeFeed";
import type { HomeTaskCard } from "@/app/api/__generated__/models/homeTaskCard";
import type { HomeTaskCardEventProperties } from "@/services/experts/experts-analytics";
import { getOpenCards } from "../HomeTasks/helpers";
import type { HomeTaskCardView } from "../HomeTasks/types";
import { viewIdOf } from "./helpers";

/** The open cards' ids in Home's order: skipped ones at the back, as the
 *  cards' stepper shows them. */
export function openCardOrder(
  views: HomeTaskCardView[],
  skippedHere: string[],
) {
  return getOpenCards(views, {}, skippedHere).map((view) => view.id);
}

/** What Home's card events say about a card: ids, its kind and place,
 *  counts and the tasks group. Never what the card says. */
export function cardEventProperties(
  card: HomeTaskCard,
  order: string[],
  group: HomeFeed["tasks_group"],
): HomeTaskCardEventProperties {
  const expertId = card.task.expert?.id ?? null;
  return {
    task_id: card.task.id,
    card_kind: card.kind,
    position: Math.max(0, order.indexOf(viewIdOf(card))),
    cards_total: order.length,
    holds: card.holds ?? 0,
    expert_id: expertId,
    owner: expertId ? "expert" : "otto",
    tasks_group: group ?? null,
    ...(group === "on" ? { "$feature/expert-tasks-test": "on" as const } : {}),
  };
}
