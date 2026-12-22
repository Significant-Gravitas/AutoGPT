"use client";

import { UserMultipleIcon } from "@hugeicons/core-free-icons";

import type { SessionSummaryResponse } from "@/app/api/__generated__/models/sessionSummaryResponse";
import { Icon } from "@/components/atoms/Icon/Icon";

import { ChatRow } from "./ChatRow";

interface Props {
  session: SessionSummaryResponse;
}

/** A shared chat the person is in, labelled without listing who else is in
 *  it. */
export function SharedChatRow({ session }: Props) {
  return (
    <ChatRow
      session={session}
      detail="Shared chat"
      icon={
        <Icon
          icon={UserMultipleIcon}
          role="img"
          aria-label="Shared with other people"
          tone="muted"
        />
      }
    />
  );
}
