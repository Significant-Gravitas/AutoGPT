import { useEffect, useId, useRef, useState } from "react";

import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { scrollbarStyles } from "@/components/styles/scrollbars";
import { cn } from "@/lib/utils";

import type { EarlierDay, EarlierDays } from "../../../../earlierDays";
import { ChoiceGroup } from "../ChoiceGroup";
import { DayRow } from "./DayRow";
import type { TeamNames } from "./TeamTerms";

const DAYS_AT_ONCE = 5;

interface Props {
  names: TeamNames;
  earlier: EarlierDays;
  getsEveryChange: boolean;
  isDrawer?: boolean;
  onPick: (day: EarlierDay) => void;
  onCancel: () => void;
}

/** The days a team can be put back to. Each acts at once. */
export function DayList({
  names,
  earlier: { days, isCut },
  getsEveryChange,
  isDrawer = false,
  onPick,
  onCancel,
}: Props) {
  const headingId = useId();
  const list = useRef<HTMLDivElement>(null);
  const [shownCount, setShownCount] = useState(DAYS_AT_ONCE);
  const shown = days.slice(0, shownCount);
  const isLong = shownCount > DAYS_AT_ONCE;
  const hasMore = days.length > shownCount;
  // One stop for Tab: what the team has now, or the first row without it.
  const stop = Math.max(
    shown.findIndex(({ isKept }) => isKept),
    0,
  );

  // The keyboard goes where the eye does: to the list as it opens, which the
  // popover sees to on a computer, then to the first of the days just added,
  // as the link may be gone.
  useEffect(() => {
    if (!isLong && !isDrawer) return;
    const rows = list.current?.querySelectorAll<HTMLElement>('[role="radio"]');
    const row = isLong
      ? rows?.[shownCount - DAYS_AT_ONCE]
      : list.current?.querySelector<HTMLElement>('[tabindex="0"]');
    row?.focus({ preventScroll: true });
    if (isLong && row && list.current) list.current.scrollTop = row.offsetTop;
  }, [isLong, isDrawer, shownCount]);

  const more = hasMore ? (
    <Button
      variant="link-quiet"
      size="inline"
      onClick={() => setShownCount((count) => count + DAYS_AT_ONCE)}
    >
      Show earlier days
    </Button>
  ) : isCut ? (
    <Text variant="small" tone="muted">
      Older days aren&apos;t kept in this list.
    </Text>
  ) : null;

  return (
    <div className={cn("flex flex-col gap-1.5", !isDrawer && "p-2 pt-3")}>
      <div className={cn("flex flex-col gap-1", !isDrawer && "px-2")}>
        <Text
          id={headingId}
          variant="body"
          weight="medium"
          className="break-words"
        >
          Put {names.inside} back to
        </Text>
        <Text variant="small" tone="muted" className="break-words">
          {names.atStart} then has the workflow as it was that day.
        </Text>
        {getsEveryChange ? (
          <Text variant="small" tone="muted" className="break-words">
            {names.atStart} stops getting every change, or the next save would
            move it on again.
          </Text>
        ) : null}
        {days.some(({ isKept }) => isKept) ? null : (
          <Text variant="small" tone="muted" className="break-words">
            What {names.inside} has now is older than the days in this list.
          </Text>
        )}
      </div>
      <div
        ref={list}
        className={cn(
          "relative",
          isDrawer && "-mx-2",
          isLong && [
            "overflow-y-auto border-t border-separator",
            // Five rows, as before there were more.
            isDrawer ? "max-h-[19rem]" : "max-h-[16.5rem]",
            scrollbarStyles,
          ],
        )}
      >
        <ChoiceGroup aria-labelledby={headingId} actsAtOnce isPlain>
          {shown.map((day, index) => (
            <DayRow
              key={day.isToday ? "today" : day.version}
              day={day}
              teamName={names.inside}
              tabIndex={index === stop ? 0 : -1}
              isDrawer={isDrawer}
              onSelect={() => onPick(day)}
            />
          ))}
        </ChoiceGroup>
      </div>
      {isDrawer ? (
        <>
          {more ? <div>{more}</div> : null}
          <Button
            variant="ghost"
            tone="secondary"
            onClick={onCancel}
            className="mt-3 w-full"
          >
            Cancel
          </Button>
        </>
      ) : (
        <div className="flex items-center justify-between gap-3 border-t border-separator pt-1.5 pl-2">
          <div className="min-w-0">{more}</div>
          <Button
            variant="ghost"
            size="row"
            tone="secondary"
            onClick={onCancel}
            className="shrink-0"
          >
            Cancel
          </Button>
        </div>
      )}
    </div>
  );
}
