import type { PauseOfTeamExpert } from "@/app/api/__generated__/models/pauseOfTeamExpert";

type Pause = PauseOfTeamExpert | null | undefined;

/** Its weekly budget did it, so nobody has to be asked. */
export function isPausedByBudget(pause: Pause) {
  return pause?.why === "weekly_budget";
}

/** As Home says it. Null when nobody did, or while that isn't known. */
export function sayWhoPaused(pause: Pause) {
  if (pause?.why !== "by_hand") return null;
  const where = pause.from_outside_the_team ? ", from outside the team" : "";
  return `${pause.paused_by_name ?? "Someone"} paused it${where}.`;
}
