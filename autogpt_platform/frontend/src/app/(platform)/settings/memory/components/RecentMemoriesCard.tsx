"use client";

import { WorkButton } from "@/app/(platform)/components/PlanLine/WorkButton";
import type { MemoryFact } from "@/app/api/__generated__/models/memoryFact";
import { Button } from "@/components/atoms/Button/Button";
import { RelativeTime } from "@/components/atoms/RelativeTime/RelativeTime";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";

interface Props {
  facts: MemoryFact[];
  isLoading: boolean;
  forgettingUuid: string | null;
  // Why "Forget a topic…" is off: it starts a chat.
  chatOffReason: string | null;
  onForget: (uuid: string) => void;
  onForgetTopic: () => void;
}

export function RecentMemoriesCard({
  facts,
  isLoading,
  forgettingUuid,
  chatOffReason,
  onForget,
  onForgetTopic,
}: Props) {
  return (
    <div className="flex flex-col rounded-large border border-border-base bg-surface px-4 py-4 shadow-message-table">
      <Text variant="body" weight="medium" as="span">
        Recent memories
      </Text>
      <Text variant="small" as="span" tone="muted">
        The latest things this memory has learned. Forget any of them.
      </Text>

      <div className="mt-2 flex flex-col divide-y divide-separator">
        {isLoading ? (
          <div className="flex flex-col gap-2 py-3">
            <Skeleton className="h-5 w-3/4" />
            <Skeleton className="h-5 w-2/3" />
            <Skeleton className="h-5 w-4/5" />
          </div>
        ) : facts.length === 0 ? (
          <Text variant="small" as="p" tone="muted" className="my-3">
            Nothing remembered yet. Memories show up here as you chat.
          </Text>
        ) : (
          facts.map((fact) => (
            <div
              key={fact.uuid}
              className="flex items-center justify-between gap-3 py-2.5"
            >
              <Text variant="small" as="span" className="min-w-0 flex-1">
                {fact.fact || `${fact.source} → ${fact.target}`}
              </Text>
              <Text
                variant="small"
                as="span"
                tone="subtle"
                className="hidden shrink-0 sm:inline"
              >
                <RelativeTime date={fact.created_at} />
              </Text>
              <Button
                variant="ghost"
                size="row"
                tone="secondary"
                className="h-7 shrink-0"
                loading={forgettingUuid === fact.uuid}
                onClick={() => onForget(fact.uuid)}
              >
                Forget
              </Button>
            </div>
          ))
        )}
      </div>

      <div className="mt-3">
        <WorkButton
          offReason={chatOffReason}
          variant="secondary"
          size="small"
          onClick={onForgetTopic}
        >
          Forget a topic…
        </WorkButton>
      </div>
    </div>
  );
}
