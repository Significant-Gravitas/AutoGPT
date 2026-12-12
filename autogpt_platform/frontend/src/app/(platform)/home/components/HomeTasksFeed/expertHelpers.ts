import type { TaskExpert } from "@/app/api/__generated__/models/taskExpert";
import { AUTOPILOT_NAME } from "@/components/molecules/AutopilotAvatar/helpers";
import { getExpertRoleLabel } from "@/services/experts/expert-role-label";
import type { HomeTaskExpertView } from "../HomeTasks/types";

export const OTTO: HomeTaskExpertView = {
  id: null,
  name: AUTOPILOT_NAME,
  role: "Head of AI",
  avatarUrl: null,
};

/** Who a card or a teammate is; the API's null is Otto. An Expert the
 *  roster no longer names still gets a name to speak with. */
export function toExpertView(
  expert: TaskExpert | null | undefined,
): HomeTaskExpertView {
  if (!expert) return OTTO;
  return {
    id: expert.id,
    name: expert.name || "Your Expert",
    // The same title the sidebar, the chat and the team page show.
    role: expert.job_title || getExpertRoleLabel(expert.role),
    avatarUrl: expert.avatar_url ?? null,
  };
}
