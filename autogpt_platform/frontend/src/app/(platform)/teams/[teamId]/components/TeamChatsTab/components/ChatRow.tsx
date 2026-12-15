import Link from "next/link";
import type { ReactNode } from "react";

import type { SessionSummaryResponse } from "@/app/api/__generated__/models/sessionSummaryResponse";
import { Text } from "@/components/atoms/Text/Text";
import { getHomeSessionHref } from "@/services/org-team/builder";

import { chatTitle, formatChatDate } from "../helpers";

interface Props {
  session: SessionSummaryResponse;
  // Under the title: who else is in a shared chat. A private one's is "Only you".
  detail?: ReactNode;
  icon?: ReactNode;
}

/** A chat in the team, opening it as Recent chats in the sidebar does. */
export function ChatRow({ session, detail, icon }: Props) {
  return (
    <li>
      <Link
        href={getHomeSessionHref(
          session.id,
          session.organization_id ?? null,
          session.team_id ?? null,
        )}
        className="flex items-center gap-3 px-4 py-3 transition-colors duration-fast hover:bg-surface-hover"
      >
        <div className="flex min-w-0 flex-1 flex-col">
          <Text variant="body" weight="medium" className="truncate">
            {chatTitle(session)}
          </Text>
          <Text variant="small" tone="muted" className="truncate">
            {detail ?? "Only you"}
          </Text>
        </div>
        {icon}
        <Text variant="small" tone="muted" className="shrink-0">
          {formatChatDate(session.updated_at)}
        </Text>
      </Link>
    </li>
  );
}
