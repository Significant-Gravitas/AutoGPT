import { avatarSource, avatarTint } from "@/features/team/helpers";
import type { Expert } from "@/lib/api/experts";
import { OTTO_AVATAR_URL, OTTO_NAME, OTTO_TINT } from "@/lib/otto";

export const APP_LINK_PREFIX = "autogpt-app://";

export interface ActivityIdentity {
  name: string;
  avatarUrl: string | null;
  tint: string;
}

/** Who the lock screen says is on the task: Otto, or the chat's expert as the team list has them. */
export function activityIdentity(
  expertID: string | null,
  experts: Expert[] | undefined,
): ActivityIdentity {
  if (!expertID) return { name: OTTO_NAME, avatarUrl: OTTO_AVATAR_URL, tint: OTTO_TINT };
  const expert = experts?.find((item) => item.id === expertID);
  if (!expert) return { name: "Your expert", avatarUrl: null, tint: OTTO_TINT };
  return {
    name: expert.name,
    avatarUrl: avatarSource(expert),
    tint: avatarTint(expert),
  };
}

/** The app's own chat route, so a tap on the activity opens the chat. */
export function chatLink(sessionID: string) {
  return `${APP_LINK_PREFIX}chat/${encodeURIComponent(sessionID)}`;
}

/** One registration per activity, token and previews choice. */
export function registrationKey(activityID: string, token: string, showPreviews: boolean) {
  return `${activityID}:${token}:${showPreviews ? 1 : 0}`;
}
