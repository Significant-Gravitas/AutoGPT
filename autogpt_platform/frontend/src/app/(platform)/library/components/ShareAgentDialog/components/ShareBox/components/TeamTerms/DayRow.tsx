import { Text } from "@/components/atoms/Text/Text";
import { RoundMark } from "@/components/molecules/TeamRow/TeamChoice";
import { cn } from "@/lib/utils";

import type { EarlierDay } from "../../../../earlierDays";

interface Props {
  day: EarlierDay;
  teamName: string;
  tabIndex: number;
  isDrawer: boolean;
  onSelect: () => void;
}

export function DayRow({ day, teamName, tabIndex, isDrawer, onSelect }: Props) {
  const line = describe(day, teamName);
  return (
    <button
      type="button"
      role="radio"
      aria-checked={day.isKept}
      tabIndex={tabIndex}
      onClick={onSelect}
      className={cn(
        "flex w-full items-center gap-3 rounded-lg px-2 text-left transition-colors outline-none hover:bg-surface-hover focus-visible:bg-surface-hover focus-visible:ring-1 focus-visible:ring-focus focus-visible:ring-inset",
        isDrawer ? "py-2.5" : "py-1.5",
      )}
    >
      <RoundMark isSelected={day.isKept} />
      <span className="flex min-w-0 flex-1 flex-col">
        <Text as="span" variant="body" weight="medium">
          {day.label}
        </Text>
        {line ? (
          <Text as="span" variant="small" tone="muted" className="break-words">
            {line}
          </Text>
        ) : null}
      </span>
    </button>
  );
}

function describe(day: EarlierDay, teamName: string) {
  if (day.isKept) return `What ${teamName} has now`;
  if (day.version === null) return "As it is now";
  return day.savedBy && `Saved by ${day.savedBy}`;
}
