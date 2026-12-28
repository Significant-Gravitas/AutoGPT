import { useState, type Dispatch, type SetStateAction } from "react";
import {
  describeCronExactly,
  isSupportedCronExpression,
  safeHumanizeCronExpression,
} from "@/lib/cron-expression-utils";

interface Options {
  /**
   * Keep the saved expression only when it can be said exactly in words, so
   * the note shown beside the fields is the schedule that will run. Anything
   * else is replaced by what the fields show.
   */
  onlyWhenDescribed?: boolean;
}

export function useSavedCron(
  initialCronExpression?: string,
  { onlyWhenDescribed = false }: Options = {},
) {
  const [hasEdits, setHasEdits] = useState(false);

  function edit<T>(set: Dispatch<SetStateAction<T>>) {
    return (value: SetStateAction<T>) => {
      setHasEdits(true);
      set(value);
    };
  }

  // The form represents a subset of cron. Opening or renaming a schedule
  // must not rewrite a range, a list or a saved uneven clock step.
  const preservedCron =
    !hasEdits &&
    initialCronExpression &&
    isSupportedCronExpression(initialCronExpression) &&
    (!onlyWhenDescribed || describeCronExactly(initialCronExpression))
      ? initialCronExpression
      : undefined;
  return { preservedCron, edit };
}

/**
 * Says what a kept schedule runs when the fields show something else (two
 * times a day, say, where the fields hold only the first), and nothing when
 * the fields already describe it. `keeps` names where the schedule came from,
 * such as a suggestion the user never set.
 */
export function getKeptScheduleNote(
  preservedCron: string | undefined,
  fieldsCron: string,
  keeps = "Keeps your current schedule",
): string | undefined {
  if (!preservedCron) return undefined;
  if (
    safeHumanizeCronExpression(preservedCron) ===
    safeHumanizeCronExpression(fieldsCron)
  ) {
    return undefined;
  }
  const kept = describeCronExactly(preservedCron);
  return kept ? `${keeps}: ${kept}` : `${keeps} as written: ${preservedCron}`;
}
