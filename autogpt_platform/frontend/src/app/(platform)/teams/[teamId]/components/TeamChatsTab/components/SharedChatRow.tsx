"use client";

import { UserMultipleIcon } from "@hugeicons/core-free-icons";

import { useChatParticipants } from "@/app/(platform)/copilot/sharing/useChatParticipants";
import type { SessionSummaryResponse } from "@/app/api/__generated__/models/sessionSummaryResponse";
import { Icon } from "@/components/atoms/Icon/Icon";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";

import { otherPeople } from "../helpers";
import { ChatRow } from "./ChatRow";

interface Props {
  session: SessionSummaryResponse;
}

/** A shared chat the person is in, with the names of everyone else in it,
 *  asked for in the chat's own organization and team. */
export function SharedChatRow({ session }: Props) {
  const currentUserId = useAuthStore((state) => state.user?.id ?? null);
  const people = useChatParticipants({
    sessionId: session.id,
    organizationId: session.organization_id ?? null,
    teamId: session.team_id ?? null,
    enabled: true,
  });
  const names = otherPeople(people.data, currentUserId);

  return (
    <ChatRow
      session={session}
      detail={names.length ? `With ${names.join(", ")}` : "Shared chat"}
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
