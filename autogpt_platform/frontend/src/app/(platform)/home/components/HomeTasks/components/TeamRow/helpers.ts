import type { FocusEvent } from "react";
import type { TaskStatusTone } from "@/app/(platform)/copilot/components/ChatTasks/components/TaskStatusDot/TaskStatusDot";
import type { HomeTeamMemberState } from "../../types";

/** Below 580 px the row scrolls sideways, and a cell just past its edge
 *  takes focus with only a sliver showing under the fade: bring it whole
 *  into view. */
export function revealCell(event: FocusEvent<HTMLElement>) {
  event.currentTarget.scrollIntoView({ block: "nearest", inline: "nearest" });
}

/** The mark on a teammate's face: needs you, a new result to look at, or
 *  work going on; none while they are free or on a schedule. */
export function faceTone(state: HomeTeamMemberState): TaskStatusTone | null {
  if (state === "needs_you") return "needs_you";
  if (state === "new_result") return "new";
  if (state === "working") return "working";
  return null;
}
