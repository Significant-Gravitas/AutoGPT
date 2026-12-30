import { firstName, needsAnswer } from "../../helpers";
import type { AnsweredHere } from "../../teamHelpers";
import type {
  HomeMotionTaskView,
  HomeTaskCardView,
  HomeTeamMemberView,
} from "../../types";

/** The tasks In motion lists: the feed's, less any whose decision is still
 *  on the page (it shows under Needs you), and before them each ask
 *  answered here since the feed was read, with what the answer said, until
 *  a read lists its task. */
export function motionRows(
  inMotion: HomeMotionTaskView[],
  decisions: HomeTaskCardView[],
  answered: AnsweredHere[],
): HomeMotionTaskView[] {
  const asking = new Set(decisions.filter(needsAnswer).map(taskOf));
  const listed = inMotion.filter((task) => !asking.has(task.id));
  const known = new Set(listed.map((task) => task.id));
  const carried: HomeMotionTaskView[] = [];
  for (const { card, line } of answered) {
    const id = taskOf(card);
    if (known.has(id) || asking.has(id)) continue;
    known.add(id);
    carried.push({
      id,
      expert: card.expert,
      title: card.title || card.label,
      line: line || `${firstName(card.expert.name)} is working on it.`,
      progress: null,
      sessionId: card.sessionId,
      organizationId: card.organizationId,
      teamId: card.teamId,
    });
  }
  return [...carried, ...listed];
}

function taskOf(card: HomeTaskCardView) {
  return card.taskId ?? card.id;
}

/** "1 task", "3 tasks". */
export function tasksCount(count: number) {
  return `${count} ${count === 1 ? "task" : "tasks"}`;
}

/** How many tasks are in motion, as the heading counts them: the rows In
 *  motion shows, else the teammates the row says are working, so Home
 *  never reads as clear while someone works. */
export function motionCount(
  rows: HomeMotionTaskView[],
  team: HomeTeamMemberView[],
) {
  if (rows.length) return rows.length;
  return team
    .filter((member) => member.state === "working")
    .reduce((sum, member) => sum + Math.max(1, member.counts?.working ?? 1), 0);
}
