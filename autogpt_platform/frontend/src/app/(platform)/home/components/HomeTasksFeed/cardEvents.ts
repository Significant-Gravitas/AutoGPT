import type { HomeFeedTasksGroup } from "@/app/api/__generated__/models/homeFeedTasksGroup";
import type { HomeTaskCard } from "@/app/api/__generated__/models/homeTaskCard";
import type { HomeTaskCardEventProperties } from "@/services/experts/experts-analytics";
import type { HomeTaskCardPlace } from "../HomeTasks/handlerTypes";

/** What Home's card events say about a card: ids, its kind, its place among
 *  the open cards, counts and the tasks group. Never what the card says. */
export function cardEventProperties(
  card: HomeTaskCard,
  place: HomeTaskCardPlace,
  group: NonNullable<HomeFeedTasksGroup>,
): HomeTaskCardEventProperties {
  const expertId = card.task.expert?.id ?? null;
  return {
    task_id: card.task.id,
    card_kind: card.kind,
    position: place.position,
    cards_total: place.total,
    holds: card.holds ?? 0,
    expert_id: expertId,
    owner: expertId ? "expert" : "otto",
    tasks_group: group,
    ...(group === "on" ? { "$feature/expert-tasks-test": "on" as const } : {}),
  };
}
