import type { HomeAttentionItem } from "@/app/api/__generated__/models/homeAttentionItem";
import type { HomeTeamExpertAction } from "@/app/api/__generated__/models/homeTeamExpertAction";
import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import type { TeamExpertLimitsUsed } from "@/app/api/__generated__/models/teamExpertLimitsUsed";
import type { TeamExpertRoutine } from "@/app/api/__generated__/models/teamExpertRoutine";
import { nameInSentence } from "@/components/molecules/TeamRow/helpers";
import { formatMoney } from "@/lib/credits";
import { isPausedByBudget, sayWhoPaused } from "@/services/experts/pause-words";

interface Need {
  kind: HomeAttentionItem["kind"];
  title: string;
  /** Null when there is no more to say than the title. */
  sentence: string | null;
  note?: string;
  /** Not after a pause that somebody wanted. */
  isWaiting: boolean;
  action: HomeTeamExpertAction;
}

interface Args {
  expert: TeamExpert;
  teamName: string;
  limitsUsed: TeamExpertLimitsUsed | null;
  waitsForApproval: boolean;
  routines: TeamExpertRoutine[];
}

/** What the expert needs from whoever manages it, in Home's words and order. */
export function listNeeds({
  expert,
  teamName,
  limitsUsed,
  waitsForApproval,
  routines,
}: Args): Need[] {
  const place = {
    organization_id: expert.organization_id,
    team_id: expert.team_id,
    expert_id: expert.id,
  };
  const needs: Need[] = [];
  if (expert.paused_at !== null) {
    const isByBudget = isPausedByBudget(expert.pause);
    needs.push({
      kind: "paused",
      title: `${expert.name} is paused`,
      sentence: isByBudget
        ? describeBudgetPause(expert.pause)
        : sayWhoPaused(expert.pause),
      // After a person's pause the question says it.
      note: isByBudget
        ? `Resume lets ${expert.name} work again for everyone in ${nameInSentence(teamName)}, and the limits count from zero.`
        : undefined,
      isWaiting: isByBudget,
      action: { ...place, action: "resume", paused_by_a_person: !isByBudget },
    });
  } else if (waitsForApproval) {
    needs.push({
      kind: "approval",
      title: `${expert.name} needs approval to spend more`,
      sentence: describeApproval(expert.budgets, limitsUsed),
      isWaiting: true,
      action: { ...place, action: "approve_more" },
    });
  }
  return [
    ...needs,
    ...routines.flatMap(({ id, title, stopped_by }) =>
      stopped_by
        ? {
            kind: "paused" as const,
            title: `“${title}” needs someone responsible`,
            sentence: `${expert.name} has stopped doing it: whoever was responsible ${
              stopped_by === "nobody_responsible"
                ? "has no account any more"
                : "no longer manages the team's experts"
            }.`,
            isWaiting: true,
            action: { ...place, action: "take_over" as const, routine_id: id },
          }
        : [],
    ),
  ];
}

function describeBudgetPause(pause: TeamExpert["pause"]) {
  const { used, weekly_budget: limit } = pause ?? {};
  return used == null || limit == null
    ? "Weekly budget reached."
    : `Weekly budget reached: ${formatMoney(used)} of ${formatMoney(limit)}.`;
}

function describeApproval(
  budgets: TeamExpert["budgets"],
  limitsUsed: TeamExpertLimitsUsed | null,
) {
  const limit = budgets?.approval_threshold ?? null;
  const window = budgets?.approval_window === "day" ? "daily" : "weekly";
  const used = limitsUsed?.[window].used ?? null;
  return used === null || limit === null
    ? null
    : `It has used ${formatMoney(used)}, and works on past ${formatMoney(limit)} only with approval.`;
}
