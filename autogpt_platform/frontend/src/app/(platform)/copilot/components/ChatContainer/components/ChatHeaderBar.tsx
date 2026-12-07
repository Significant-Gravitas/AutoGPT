"use client";

import type { ExpertIdentity } from "../../../useExpertMap";
import { ChatHeaderMenu } from "./ChatHeaderMenu/ChatHeaderMenu";
import { ThreadIdentity } from "../../ChatMessagesContainer/components/ThreadIdentity";

interface Props {
  expertIdentity?: ExpertIdentity | null;
  isResolvingExpertIdentity?: boolean;
  sessionId: string;
}

/** The chat's header from `lg` up: who the thread is with on the left; the
 *  panel controls (ContextPanelToggle) are laid over its right end. Smaller
 *  screens float both as chips instead (ThreadHeader). */
export function ChatHeaderBar({
  expertIdentity,
  isResolvingExpertIdentity,
  sessionId,
}: Props) {
  return (
    <header className="flex h-11 shrink-0 items-center gap-1 border-b border-border-base bg-surface pr-52 pl-4 max-lg:hidden">
      <ThreadIdentity
        inline
        className="min-w-0"
        expertIdentity={expertIdentity}
        isResolvingExpertIdentity={isResolvingExpertIdentity}
      />
      <ChatHeaderMenu sessionId={sessionId} />
    </header>
  );
}
