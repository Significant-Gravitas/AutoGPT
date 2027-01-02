import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";

import { formatWhen } from "@/services/experts/reader-dates";
import type { Run } from "../../../useTeamRuns";
import { describeRun } from "../helpers";
import { RunSign } from "./RunSign";

interface Props {
  run: Run;
  timeZone: string;
  /** It is the one open beside the list. */
  isOpen: boolean;
  onOpen: () => void;
}

const ROW_CLASS = "flex w-full items-start gap-3 px-4 py-3 text-left";

export function RunRow({ run, timeZone, isOpen, onOpen }: Props) {
  const content = (
    <>
      <span className="mt-0.5 flex shrink-0">
        <RunSign run={run} />
      </span>
      <span className="flex min-w-0 flex-1 flex-col">
        <span className="flex items-baseline justify-between gap-3">
          <Text
            as="span"
            variant="body"
            weight="medium"
            tone="primary"
            className="min-w-0 truncate"
          >
            {run.title}
          </Text>
          <Text as="span" variant="small" tone="muted" className="shrink-0">
            {formatWhen(new Date(run.started_at), { timeZone })}
          </Text>
        </span>
        <Text
          as="span"
          variant="small"
          tone="secondary"
          className="line-clamp-2"
        >
          {describeRun(run)}
        </Text>
      </span>
    </>
  );
  // Without a chat there is nothing to open.
  if (!run.session_id) {
    return (
      <li>
        <div className={ROW_CLASS}>{content}</div>
      </li>
    );
  }
  return (
    <li>
      <button
        type="button"
        aria-current={isOpen || undefined}
        onClick={onOpen}
        className={cn(
          ROW_CLASS,
          "transition-colors outline-none hover:bg-surface-muted focus-visible:ring-2 focus-visible:ring-focus focus-visible:ring-inset",
          isOpen && "bg-surface-hover hover:bg-surface-hover",
        )}
      >
        {content}
      </button>
    </li>
  );
}
