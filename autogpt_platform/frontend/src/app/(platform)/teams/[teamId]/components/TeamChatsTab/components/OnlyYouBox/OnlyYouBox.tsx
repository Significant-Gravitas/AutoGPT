"use client";

import {
  ArrowDown01Icon,
  Folder01Icon,
  ViewOffSlashIcon,
} from "@hugeicons/core-free-icons";
import Link from "next/link";

import { useChatWork } from "@/app/(platform)/components/PlanLine/useChatWork";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";

import { getTeamFilesHref, isLongTeamName } from "../../../../../helpers";
import { RowsSkeleton } from "../../../TeamPlaceSkeleton";
import { BoxHeading } from "../BoxHeading";
import { ChatRow } from "../ChatRow";
import { LeaveFoot } from "./LeaveFoot";
import { LoadFailed, ROW_CLASS, RowArrow, RowList } from "../RowList";
import { StartChatRow } from "../StartChatRow/StartChatRow";
import { useOnlyYouBox } from "./useOnlyYouBox";

interface Props {
  orgID: string;
  orgName: string;
  team: TeamResponse;
  onLeave: () => void;
}

/** What only this person sees in the team: their chats and their files. */
export function OnlyYouBox({ orgID, orgName, team, onLeave }: Props) {
  const {
    now,
    ownExperts,
    expertOf,
    chats,
    total,
    hasMoreToShow,
    hasOlder,
    showAll,
    files,
    isLoading,
    isChatsError,
    refetchChats,
  } = useOnlyYouBox({ orgID, teamID: team.id });
  const canChat = useChatWork(orgID).offReason === null;
  const hasFiles = files.count > 0 || files.isMore;
  const isEmpty = !chats.length && !hasFiles;
  const hasFailed = isChatsError || files.isError;

  return (
    <section
      aria-label="Only you"
      className="flex min-w-0 flex-col gap-3 rounded-2xl border border-border-base bg-surface p-4"
    >
      <BoxHeading
        icon={ViewOffSlashIcon}
        title="Only you"
        detail={
          isLongTeamName(team.name)
            ? "Your chats and files here"
            : `Your chats and files in ${team.name}`
        }
      />
      <StartChatRow
        orgID={orgID}
        teamID={team.id}
        experts={ownExperts.experts}
      />
      {ownExperts.isError ? (
        <LoadFailed
          message={`We couldn't load your experts in ${team.name}.`}
          onRetry={() => void ownExperts.refetch()}
        />
      ) : null}
      {isChatsError ? (
        <LoadFailed
          message={`We couldn't load your chats in ${team.name}.`}
          onRetry={() => void refetchChats()}
        />
      ) : null}
      {files.isError ? (
        <LoadFailed
          message={`We couldn't load your files in ${team.name}.`}
          onRetry={() => void files.refetch()}
        />
      ) : null}
      {isLoading ? (
        <RowsSkeleton />
      ) : isEmpty ? (
        hasFailed || hasOlder ? null : (
          <Text variant="small" tone="secondary">
            Nothing here yet.
            {canChat ? " Start a chat and it shows up in this box." : null}
          </Text>
        )
      ) : (
        <RowList>
          {chats.map((session) => (
            <ChatRow
              key={session.id}
              session={session}
              expert={expertOf(session)}
              now={now}
            />
          ))}
          {hasMoreToShow ? (
            <li>
              <button type="button" className={ROW_CLASS} onClick={showAll}>
                <Text
                  as="span"
                  variant="body"
                  weight="medium"
                  tone="secondary"
                  className="min-w-0 flex-1"
                >
                  All {total} of your chats here
                </Text>
                <Icon
                  icon={ArrowDown01Icon}
                  size={16}
                  tone="muted"
                  className="shrink-0"
                />
              </button>
            </li>
          ) : null}
          {hasFiles ? (
            <li>
              <Link href={getTeamFilesHref(team.id)} className={ROW_CLASS}>
                <span className="flex size-8 shrink-0 items-center justify-center rounded-full border border-separator text-foreground-secondary">
                  <Icon icon={Folder01Icon} size={16} />
                </span>
                <Text
                  as="span"
                  variant="body"
                  weight="medium"
                  className="min-w-0 flex-1"
                >
                  Your files here
                </Text>
                {files.count ? (
                  <Text as="span" variant="small" tone="muted" tabular>
                    {files.isMore ? `${files.count}+` : files.count}
                  </Text>
                ) : null}
                <RowArrow />
              </Link>
            </li>
          ) : null}
        </RowList>
      )}
      {hasOlder ? (
        <Text variant="small" tone="muted" className="mx-1">
          These are your most recent chats here. Find older ones in Recent chats
          in the sidebar.
        </Text>
      ) : null}
      <LeaveFoot
        orgID={orgID}
        orgName={orgName}
        team={team}
        onLeave={onLeave}
      />
    </section>
  );
}
