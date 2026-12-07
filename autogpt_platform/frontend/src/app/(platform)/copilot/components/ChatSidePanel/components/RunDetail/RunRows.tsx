"use client";

import { ArrowRight01Icon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { OverflowText } from "@/components/atoms/OverflowText/OverflowText";
import { getRunStatusInfo } from "@/components/molecules/RunStatusBadge/RunStatusBadge";
import { getRunStatusDisplay } from "../../../WorkspaceFileCards/runStatus";

export interface RunRowItem {
  key: string;
  title: string;
  detail?: string | null;
  status: string;
  onSelect: () => void;
}

interface Props {
  runs: RunRowItem[];
}

/** Runs in a card, each opening its detail: the status as an icon, then
 *  what ran and when. */
export function RunRows({ runs }: Props) {
  return (
    <div className="flex flex-col rounded-2xl border border-border-base bg-surface p-1.5">
      {runs.map((run) => (
        <RunRowButton key={run.key} run={run} />
      ))}
    </div>
  );
}

function RunRowButton({ run }: { run: RunRowItem }) {
  const status = getRunStatusDisplay(run.status);
  return (
    <button
      type="button"
      onClick={run.onSelect}
      className="flex w-full min-w-0 items-center gap-3 rounded-lg px-2.5 py-2 text-left transition-colors duration-fast ease-out hover:bg-surface-hover/70 focus-visible:ring-2 focus-visible:ring-focus focus-visible:outline-none"
    >
      <span className="flex size-8 shrink-0 items-center justify-center rounded-lg bg-surface-hover">
        <Icon
          icon={status.icon}
          size={16}
          tone={status.tone}
          spin={status.spin}
          aria-label={getRunStatusInfo(run.status).label}
        />
      </span>
      <span className="flex min-w-0 flex-1 flex-col">
        <OverflowText
          value={run.title}
          variant="body"
          tone="primary"
          overflow="fade"
        />
        {run.detail && (
          <OverflowText
            value={run.detail}
            variant="body"
            tone="muted"
            overflow="fade"
          />
        )}
      </span>
      <Icon icon={ArrowRight01Icon} size={16} tone="muted" />
    </button>
  );
}
