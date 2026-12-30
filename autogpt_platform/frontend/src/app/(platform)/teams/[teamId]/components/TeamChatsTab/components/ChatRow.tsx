import Link from "next/link";

import type { ExpertIdentity } from "@/app/(platform)/copilot/useExpertMap";
import type { SessionSummaryResponse } from "@/app/api/__generated__/models/sessionSummaryResponse";
import { LoadingSpinner } from "@/components/atoms/LoadingSpinner/LoadingSpinner";
import { Text } from "@/components/atoms/Text/Text";
import { AUTOPILOT_NAME } from "@/components/molecules/AutopilotAvatar/helpers";
import { getHomeSessionHref } from "@/services/org-team/builder";

import { chatTitle, formatChatTime } from "../helpers";
import { ChatFace } from "./ChatFace";
import { ROW_CLASS } from "./RowList";

interface Props {
  session: SessionSummaryResponse;
  // Whom the chat is with: null for Otto, undefined until the experts load.
  expert: ExpertIdentity | null | undefined;
  now: number;
}

/** A chat in the team, opening it as Recent chats in the sidebar does. */
export function ChatRow({ session, expert, now }: Props) {
  return (
    <li>
      <Link
        href={getHomeSessionHref(
          session.id,
          session.organization_id ?? null,
          session.team_id ?? null,
        )}
        className={ROW_CLASS}
      >
        <ChatFace expert={expert} size={32} />
        <div className="flex min-w-0 flex-1 flex-col">
          <Text variant="body" weight="medium" className="truncate">
            {chatTitle(session)}
          </Text>
          <Text variant="small" tone="muted" className="truncate">
            {expert === undefined ? " " : (expert?.name ?? AUTOPILOT_NAME)}
          </Text>
        </div>
        {session.is_processing ? (
          <span className="inline-flex shrink-0 items-center gap-1.5">
            <LoadingSpinner size="small" />
            <Text as="span" variant="small" tone="muted">
              Working
            </Text>
          </span>
        ) : (
          <Text variant="small" tone="muted" className="shrink-0">
            {formatChatTime(session.updated_at, now)}
          </Text>
        )}
      </Link>
    </li>
  );
}
