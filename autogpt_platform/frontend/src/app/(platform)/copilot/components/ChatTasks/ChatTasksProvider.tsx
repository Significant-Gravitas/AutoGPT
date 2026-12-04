"use client";

import type { ReactNode } from "react";
import { ChatTasksContext } from "./ChatTasksContext";
import { useChatTasksState, type ChatTasksArgs } from "./useChatTasksState";

interface Props extends ChatTasksArgs {
  children: ReactNode;
}

/** The chat's tasks for everything inside the transcript: the cards after
 *  their rows, the quotes above updates, and the approval queue, which
 *  leaves out what a card already asks. Mounted only while tasks are on, so
 *  with them off the chat makes no task request at all. */
export function ChatTasksProvider({ children, ...args }: Props) {
  const value = useChatTasksState(args);
  return <ChatTasksContext value={value}>{children}</ChatTasksContext>;
}
