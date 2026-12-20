import { useState, type Dispatch, type SetStateAction } from "react";
import { isSupportedCronExpression } from "@/lib/cron-expression-utils";

export function useSavedCron(initialCronExpression?: string) {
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
    isSupportedCronExpression(initialCronExpression)
      ? initialCronExpression
      : undefined;
  return { preservedCron, edit };
}
