"use client";

import { type ReactNode, useState } from "react";

import type { ReceivedGrantResponse } from "@/app/api/__generated__/models/receivedGrantResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";

import { SharedWorkflowRow } from "./components/SharedWorkflowRow";

const SHOWN_AT_FIRST = 6;

interface Props {
  organizationId: string | null;
  grants: ReceivedGrantResponse[];
  /** What a row says about its share, with the square of the team it names. */
  describe: (grant: ReceivedGrantResponse) => {
    mark: ReactNode;
    line: ReactNode;
  };
  /** Said in place of the rows when they couldn't be loaded. */
  failure: string | null;
  isRetrying: boolean;
  onRetry: () => void;
}

/** What was shared with one or more teams, as rows. */
export function ReceivedWorkflows({
  organizationId,
  grants,
  describe,
  failure,
  isRetrying,
  onRetry,
}: Props) {
  const [isExpanded, setIsExpanded] = useState(false);

  if (failure)
    return (
      <div className="flex flex-wrap items-center gap-3">
        <Text variant="body" tone="secondary" role="alert">
          {failure}
        </Text>
        <Button
          variant="secondary"
          size="small"
          loading={isRetrying}
          onClick={onRetry}
        >
          Try again
        </Button>
      </div>
    );

  const shown = isExpanded ? grants : grants.slice(0, SHOWN_AT_FIRST);

  return (
    <div className="overflow-hidden rounded-2xl border border-border-base bg-surface">
      <ul className="divide-y divide-separator">
        {shown.map((grant) => (
          <SharedWorkflowRow
            key={grant.id}
            grant={grant}
            organizationId={organizationId}
            {...describe(grant)}
          />
        ))}
      </ul>
      {shown.length < grants.length ? (
        <div className="flex justify-center border-t border-separator p-2">
          <Button
            variant="ghost"
            size="small"
            tone="secondary"
            onClick={() => setIsExpanded(true)}
          >
            Show all {grants.length}
          </Button>
        </div>
      ) : null}
    </div>
  );
}
