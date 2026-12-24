"use client";

import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";

import { ChatRow } from "./components/ChatRow";
import { SharedChatRow } from "./components/SharedChatRow";
import { useTeamChatsTab } from "./useTeamChatsTab";

interface Props {
  orgID: string;
  teamID: string;
  teamName: string;
}

export function TeamChatsTab({ orgID, teamID, teamName }: Props) {
  const { own, shared, hasMore, isLoading, isError, refetch } = useTeamChatsTab(
    { orgID, teamID },
  );

  if (isError) {
    return (
      <ErrorCard
        context="chats"
        responseError={{
          message: `We couldn't load your chats in ${teamName}.`,
        }}
        onRetry={() => refetch()}
      />
    );
  }
  if (isLoading) return <Skeleton className="h-40 w-full" />;

  return (
    <div className="flex flex-col gap-6">
      <section aria-label={`Your chats in ${teamName}`}>
        <SectionTitle title={`Your chats in ${teamName}`} note="Only you" />
        {own.length ? (
          <ul className="flex flex-col divide-y divide-separator rounded-lg border border-separator bg-surface">
            {own.map((session) => (
              <ChatRow key={session.id} session={session} />
            ))}
          </ul>
        ) : (
          <Text variant="body" tone="secondary">
            You have no chats of your own in {teamName} yet. Start one with New
            chat.
          </Text>
        )}
      </section>
      {shared.length ? (
        <section aria-label="Shared chats you're in">
          <SectionTitle title="Shared chats you're in" />
          <ul className="flex flex-col divide-y divide-separator rounded-lg border border-separator bg-surface">
            {shared.map((session) => (
              <SharedChatRow key={session.id} session={session} />
            ))}
          </ul>
        </section>
      ) : null}
      {hasMore ? (
        <Text variant="small" tone="muted">
          These are your most recent chats in {teamName}. Find older ones in
          Recent chats in the sidebar.
        </Text>
      ) : null}
    </div>
  );
}

function SectionTitle({ title, note }: { title: string; note?: string }) {
  return (
    <div className="mb-2 flex items-baseline gap-2">
      <Text variant="small" weight="medium" tone="secondary" as="h2">
        {title}
      </Text>
      {note ? (
        <Text variant="small" tone="muted">
          {note}
        </Text>
      ) : null}
    </div>
  );
}
