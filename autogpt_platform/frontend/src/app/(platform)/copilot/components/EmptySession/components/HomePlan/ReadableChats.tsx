import Link from "next/link";

import {
  getGetV2ListSessionsQueryKey,
  useGetV2ListSessions,
} from "@/app/api/__generated__/endpoints/chat/chat";
import { okData } from "@/app/api/helpers";
import { RelativeTime } from "@/components/atoms/RelativeTime/RelativeTime";
import { Text } from "@/components/atoms/Text/Text";
import {
  getTeamScopedQueryKey,
  getTenantRequestInit,
} from "@/components/contextual/TeamPicker/helpers";
import { getHomeSessionHref } from "@/services/org-team/builder";

import type { ExpertIdentity } from "../../../../useExpertMap";
import { ExpertAvatar } from "../../../ChatMessagesContainer/components/ExpertAvatar/ExpertAvatar";

const SHOWN_CHATS = 3;

interface Props {
  organizationId: string;
  expertsById: ReadonlyMap<string, ExpertIdentity>;
}

/** Under Home's message box while the plan keeps it off: chats stay open to
 *  read. */
export function ReadableChats({ organizationId, expertsById }: Props) {
  const params = { limit: SHOWN_CHATS, pinned_first: false };
  const { data } = useGetV2ListSessions(params, {
    query: {
      queryKey: getTeamScopedQueryKey(
        getGetV2ListSessionsQueryKey(params),
        organizationId,
        null,
      ),
      select: okData,
    },
    request: getTenantRequestInit(organizationId, null),
  });
  const chats = data?.sessions.slice(0, SHOWN_CHATS) ?? [];
  if (chats.length === 0) return null;

  return (
    <section
      aria-label="Your recent chats"
      className="mx-auto mb-6 w-full max-w-[42rem] text-left"
    >
      <div className="mb-2 flex items-baseline justify-between gap-3 px-1">
        <Text variant="small" weight="medium" tone="secondary" as="h2">
          Your recent chats
        </Text>
        <Text variant="small" tone="muted">
          Open to read
        </Text>
      </div>
      <ul className="flex flex-col divide-y divide-separator overflow-hidden rounded-lg border border-separator bg-surface">
        {chats.map((chat) => {
          const expert = chat.expert_id
            ? expertsById.get(chat.expert_id)
            : undefined;
          return (
            <li key={chat.id}>
              <Link
                href={getHomeSessionHref(
                  chat.id,
                  chat.organization_id ?? null,
                  chat.team_id ?? null,
                )}
                className="flex items-center gap-3 px-4 py-3 transition-colors duration-fast hover:bg-surface-hover"
              >
                <ExpertAvatar
                  size="sm"
                  name={expert?.name ?? "Otto"}
                  avatarUrl={expert?.avatarUrl ?? null}
                  color={expert?.color}
                  isAutopilot={!chat.expert_id}
                  isLoading={Boolean(chat.expert_id) && !expert}
                />
                <Text
                  variant="body"
                  weight="medium"
                  className="min-w-0 flex-1 truncate"
                >
                  {chat.title?.trim() || "Untitled chat"}
                </Text>
                <Text variant="small" tone="muted" className="shrink-0">
                  <RelativeTime date={chat.updated_at} variant="short" />
                </Text>
              </Link>
            </li>
          );
        })}
      </ul>
    </section>
  );
}
