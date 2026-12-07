"use client";

import type { ExpertIdentity } from "../../../useExpertMap";
import { ChatHeaderMenu } from "./ChatHeaderMenu/ChatHeaderMenu";
import { ThreadIdentity } from "../../ChatMessagesContainer/components/ThreadIdentity";
import { useProfileToggle } from "../../ChatSidePanel/useProfileToggle";

interface Props {
  expertIdentity?: ExpertIdentity | null;
  isResolvingExpertIdentity?: boolean;
  sessionId: string;
}

/** The chat's header from `lg` up: who the thread is with on the left; the
 *  (the name opens their profile); the panel controls (ContextPanelToggle) are laid over its right end. Smaller
 *  screens float both as chips instead (ThreadHeader). */
export function ChatHeaderBar({
  expertIdentity,
  isResolvingExpertIdentity,
  sessionId,
}: Props) {
  const { isProfileOpen, toggleProfile } = useProfileToggle();
  return (
    <header className="flex h-11 shrink-0 items-center gap-1 border-b border-border-base bg-surface pr-52 pl-4 max-lg:hidden">
      {/* The name is the way to who the chat is with: it opens their
          profile in the side panel. */}
      <button
        type="button"
        onClick={toggleProfile}
        aria-label={isProfileOpen ? "Close profile" : "Open profile"}
        aria-pressed={isProfileOpen}
        className="-ml-1.5 flex min-w-0 rounded-lg px-1.5 py-1 transition-colors duration-fast ease-out hover:bg-surface-hover focus-visible:ring-2 focus-visible:ring-focus focus-visible:outline-none"
      >
        <ThreadIdentity
          inline
          focusable={false}
          className="min-w-0"
          expertIdentity={expertIdentity}
          isResolvingExpertIdentity={isResolvingExpertIdentity}
        />
      </button>
      <ChatHeaderMenu sessionId={sessionId} />
    </header>
  );
}
