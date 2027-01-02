import { useState } from "react";
import {
  type CustomIntervalUnit,
  getCustomIntervalError,
  parseCustomInterval,
} from "@/lib/cron-expression-utils";

export interface CustomIntervalDraft {
  value: string;
  unit: CustomIntervalUnit;
}

interface Args {
  interval: CustomIntervalDraft;
  onChange: (interval: CustomIntervalDraft) => void;
}

function errorOf(interval: CustomIntervalDraft) {
  return getCustomIntervalError(
    interval.unit,
    parseCustomInterval(interval.value),
  );
}

function isCustomIntervalUnit(unit: string): unit is CustomIntervalUnit {
  return unit === "minutes" || unit === "hours" || unit === "days";
}

// The field keeps exactly what was typed, and invalid values are flagged,
// prefilled ones included. Only an empty or zero value (or one that isn't
// digits yet) waits until the user leaves the field or changes the unit; any
// other invalid value, such as one above the range or an uneven minute
// interval, is flagged as typed, since appending digits can't fix it.
export function useCustomIntervalField({ interval, onChange }: Args) {
  const [isMidEdit, setIsMidEdit] = useState(false);
  const error = errorOf(interval);

  function handleValueChange(e: React.ChangeEvent<HTMLInputElement>) {
    const next = { ...interval, value: e.target.value };
    const value = parseCustomInterval(next.value);
    setIsMidEdit(Number.isNaN(value) || value === 0);
    onChange(next);
  }

  function handleBlur() {
    setIsMidEdit(false);
  }

  function handleUnitChange(unit: string) {
    if (!isCustomIntervalUnit(unit)) return;
    setIsMidEdit(false);
    onChange({ ...interval, unit });
  }

  return {
    error: isMidEdit ? undefined : error,
    handleValueChange,
    handleBlur,
    handleUnitChange,
  };
}
