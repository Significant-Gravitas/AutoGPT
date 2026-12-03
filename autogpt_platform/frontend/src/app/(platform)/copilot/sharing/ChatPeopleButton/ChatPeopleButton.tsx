"use client";

import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { UserMultipleIcon } from "@hugeicons/core-free-icons";
import type { UIMessage } from "ai";
import { useState } from "react";
import { ChatPeopleDialog } from "../ChatPeopleDialog/ChatPeopleDialog";

interface Props {
  sessionId: string;
  organizationId: string | null;
  teamId: string | null;
  /** The chat's messages, read when the dialog opens: a stable getter, so a
   *  streamed reply doesn't re-render the header it sits in. */
  readMessages: () => UIMessage[];
}

/** Opens who is in the chat: add people, take them out, or leave. */
export function ChatPeopleButton({ readMessages, ...scope }: Props) {
  const [openedWith, setOpenedWith] = useState<UIMessage[] | null>(null);

  return (
    <>
      <Button
        type="button"
        variant="ghost"
        size="icon-sm"
        aria-label="People in this chat"
        onClick={() => setOpenedWith(readMessages())}
      >
        <Icon icon={UserMultipleIcon} size={16} tone="emphasis-soft" />
      </Button>
      {openedWith && (
        <ChatPeopleDialog
          {...scope}
          messages={openedWith}
          open
          onOpenChange={(open) => {
            if (!open) setOpenedWith(null);
          }}
        />
      )}
    </>
  );
}
