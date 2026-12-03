import type { SharedCopyPreview } from "@/app/api/__generated__/models/sharedCopyPreview";
import type { SharedCopyRequestHistory } from "@/app/api/__generated__/models/sharedCopyRequestHistory";
import { Select } from "@/components/atoms/Select/Select";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { useId } from "react";
import {
  describeMessageCount,
  describeToolSources,
  HISTORY_OPTIONS,
} from "../../../helpers";

interface Props {
  history: SharedCopyRequestHistory;
  onHistoryChange: (history: SharedCopyRequestHistory) => void;
  startOptions: { value: string; label: string }[];
  fromSequence: number | null;
  onFromSequenceChange: (sequence: number) => void;
  preview: SharedCopyPreview | undefined;
  isLoadingPreview: boolean;
}

export function HistoryChoice({
  history,
  onHistoryChange,
  startOptions,
  fromSequence,
  onFromSequenceChange,
  preview,
  isLoadingPreview,
}: Props) {
  const groupName = useId();
  const options = HISTORY_OPTIONS.filter(
    (option) => option.value !== "from_message" || startOptions.length > 0,
  );
  const tools = preview ? describeToolSources(preview.tools_used) : [];

  return (
    <div className="flex flex-col gap-3">
      <div
        role="radiogroup"
        aria-label="How much of this chat they see"
        className="flex flex-wrap gap-x-4 gap-y-2"
      >
        {options.map((option) => (
          <label
            key={option.value}
            className="flex cursor-pointer items-center gap-2"
          >
            <input
              type="radio"
              name={groupName}
              value={option.value}
              checked={history === option.value}
              onChange={() => onHistoryChange(option.value)}
              className="size-4 accent-action-hover"
            />
            <Text variant="body" as="span">
              {option.label}
            </Text>
          </label>
        ))}
      </div>
      {history === "from_message" && (
        <Select
          id="shared-history-start"
          label="Start from"
          labelVariant="small"
          size="small"
          placeholder="Choose one of the messages people sent"
          value={fromSequence === null ? "" : String(fromSequence)}
          onValueChange={(value) => onFromSequenceChange(Number(value))}
          options={startOptions}
        />
      )}
      <div aria-live="polite" className="flex flex-col gap-1">
        {isLoadingPreview ? (
          <Skeleton className="h-5 w-48" />
        ) : preview ? (
          <>
            <Text variant="body">
              {describeMessageCount(preview.message_count)}
            </Text>
            {tools.length > 0 && (
              <Text variant="small" tone="secondary">
                Results in them came from: {tools.join(", ")}.
              </Text>
            )}
          </>
        ) : null}
      </div>
    </div>
  );
}
