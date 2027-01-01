"use client";

import { PlanLine } from "@/app/(platform)/components/PlanLine/PlanLine";
import { WorkButton } from "@/app/(platform)/components/PlanLine/WorkButton";
import { useChatWork } from "@/app/(platform)/components/PlanLine/useChatWork";
import { Button } from "@/components/atoms/Button/Button";
import { LoadingSpinner } from "@/components/atoms/LoadingSpinner/LoadingSpinner";
import { Text } from "@/components/atoms/Text/Text";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";
import { SchedulesUnavailableNotice } from "../SchedulesUnavailableNotice/SchedulesUnavailableNotice";
import { NEW_SCHEDULED_TASK_PROMPT } from "../guidedPrompts";
import { EmptyFollowups } from "./components/EmptyFollowups/EmptyFollowups";
import { FollowupListItem } from "./components/FollowupListItem/FollowupListItem";
import { GraphScheduleListItem } from "./components/GraphScheduleListItem/GraphScheduleListItem";
import { PausedChatListItem } from "./components/PausedChatListItem/PausedChatListItem";
import { useSchedulesPanel } from "./useSchedulesPanel";
import { PlusSignIcon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { useAuth } from "@/lib/auth/hooks/useAuth";

interface Props {
  onGuidedPrompt: (prompt: string) => void;
  withHeading?: boolean;
}

export function SchedulesPanel({ onGuidedPrompt, withHeading = true }: Props) {
  const {
    schedules,
    paused,
    isLoading,
    unavailable,
    retryUnavailable,
    retrying,
    error,
    partialError,
  } = useSchedulesPanel();
  // A new one is set up in a chat.
  const { offReason: chatOffReason } = useChatWork();
  const { user } = useAuth();
  const visibleSchedules = schedules.filter(
    (schedule) =>
      schedule.kind === "graph" || schedule.item.user_id === user?.id,
  );

  return (
    <section className="space-y-6">
      <header className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
        <div className="flex min-w-0 flex-col gap-2">
          {withHeading && <Text variant="h2">Scheduled</Text>}
          <Text variant="body" tone="muted">
            Every automated job in one place — your experts&apos; scheduled
            follow-ups and recurring workflow runs from the builder. Open an
            item to view its chat or workflow, or cancel one you no longer need.
          </Text>
        </div>
        <div className="flex flex-shrink-0 items-center gap-2">
          <WorkButton
            offReason={chatOffReason}
            variant="primary"
            size="small"
            onClick={() => onGuidedPrompt(NEW_SCHEDULED_TASK_PROMPT)}
            data-testid="schedule-new-button"
          >
            <Icon icon={PlusSignIcon} className="mr-1 h-4 w-4" />
            New scheduled task
          </WorkButton>
        </div>
      </header>
      {withHeading ? <PlanLine /> : null}

      {partialError && (
        <div className="rounded-md border border-warning-border bg-warning-surface px-3 py-2">
          <Text
            variant="body"
            tone="warning"
            data-testid="schedules-partial-error"
          >
            Some scheduled items couldn&apos;t be loaded — showing the ones that
            did. Refresh to try again.
          </Text>
        </div>
      )}

      <SchedulesUnavailableNotice
        show={unavailable}
        retrying={retrying}
        onRetry={retryUnavailable}
      />

      {paused.length > 0 && (
        <ul
          className="flex flex-col gap-3"
          data-testid="paused-chats-list"
          aria-label="Paused scheduled chats"
        >
          {paused.map((chat) => (
            <li key={`paused:${chat.schedule_key}`}>
              <PausedChatListItem paused={chat} />
            </li>
          ))}
        </ul>
      )}

      {error ? (
        <ErrorCard
          responseError={{
            message:
              error instanceof Error
                ? error.message
                : "Failed to load schedules",
          }}
          context="scheduled items"
        />
      ) : isLoading ? (
        <div
          className="flex items-center justify-center py-16"
          data-testid="followups-loading"
        >
          <LoadingSpinner />
        </div>
      ) : visibleSchedules.length === 0 ? (
        paused.length === 0 && !unavailable && <EmptyFollowups />
      ) : (
        <ul
          className="flex flex-col gap-3"
          data-testid="followups-list"
          aria-label="Scheduled items"
        >
          {visibleSchedules.map((schedule) => (
            <li key={`${schedule.kind}:${schedule.item.id}`}>
              {schedule.kind === "copilot_turn" ? (
                <FollowupListItem
                  followup={schedule.item}
                  canDelete={schedule.item.user_id === user?.id}
                />
              ) : (
                <GraphScheduleListItem
                  schedule={schedule.item}
                  canDelete={schedule.item.user_id === user?.id}
                />
              )}
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
