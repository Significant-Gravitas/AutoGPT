"use client";

import { AUTOPILOT_NAME } from "@/components/molecules/AutopilotAvatar/helpers";
import { createContext } from "react";
import {
  FALLBACK_ARCHIVED_NAME,
  type ExpertIdentity,
} from "../../useExpertMap";

/** What the chat's own lines read from the chat they are in. */
export interface ChatCopy {
  /** Who an answered approval goes to: the chat's Expert with tasks on, else
   *  Otto. Null while the Expert's name loads, for lines that name no one. */
  answerer: string | null;
  /** Tasks are on in this chat: a to-do list's items are its task's steps. */
  tasksOn: boolean;
}

/** Outside a chat, and in every chat with tasks off, the lines read as on
 *  dev: Otto, and the to-do list's own words. */
export const ChatCopyContext = createContext<ChatCopy>({
  answerer: AUTOPILOT_NAME,
  tasksOn: false,
});

interface AnswererArgs {
  tasksOn: boolean;
  expertIdentity?: ExpertIdentity | null;
  isResolvingExpertIdentity: boolean;
}

/** With tasks on, a chat's answers go to its own Expert (Otto in his own
 *  chat). An Expert the roster no longer has, or one still loading, is not
 *  named. */
export function chatAnswerer({
  tasksOn,
  expertIdentity,
  isResolvingExpertIdentity,
}: AnswererArgs): string | null {
  if (!tasksOn) return AUTOPILOT_NAME;
  if (expertIdentity) {
    return expertIdentity.name === FALLBACK_ARCHIVED_NAME
      ? null
      : expertIdentity.name;
  }
  return isResolvingExpertIdentity ? null : AUTOPILOT_NAME;
}
