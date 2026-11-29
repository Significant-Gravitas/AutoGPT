"use client";

import type { InterviewDetails } from "@/app/api/__generated__/models/interviewDetails";
import { profileRowsOf } from "../helpers";
import { ProfileCardEnding } from "./ProfileCardEnding";

interface Props {
  arm: string | null;
  details: InterviewDetails | null;
}

// The profile card filling in above the typed chat while the interview runs,
// on a screen too narrow for it to sit beside the chat.
export function LiveEnding({ arm, details }: Props) {
  if (arm !== "02-profile-card") return null;
  const rows = profileRowsOf(details);
  return rows.length > 0 ? <ProfileCardEnding rows={rows} isLive /> : null;
}
