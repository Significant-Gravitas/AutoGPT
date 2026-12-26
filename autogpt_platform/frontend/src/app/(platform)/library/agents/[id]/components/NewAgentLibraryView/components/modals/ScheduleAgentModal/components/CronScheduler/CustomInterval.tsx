"use client";

import React from "react";
import { Input } from "@/components/atoms/Input/Input";
import { Select } from "@/components/atoms/Select/Select";
import { CUSTOM_INTERVAL_MAX } from "@/lib/cron-expression-utils";
import {
  type CustomIntervalDraft,
  useCustomIntervalField,
} from "@/lib/hooks/useCustomIntervalField";

interface Props {
  value: CustomIntervalDraft;
  preserveSavedTiming: boolean;
  onChange: (v: CustomIntervalDraft) => void;
}

export function CustomInterval({
  value,
  onChange,
  preserveSavedTiming,
}: Props) {
  const {
    error: intervalError,
    handleValueChange,
    handleBlur,
    handleUnitChange,
  } = useCustomIntervalField({ interval: value, onChange });

  const error = preserveSavedTiming ? undefined : intervalError;

  return (
    // Input and Select fill their parent, so each gets a box of its own: a
    // `max-w-*` on the field alone leaves the wrapper full width and shoves
    // the unit select off the right edge of the dialog.
    <div className="flex min-w-0 items-start gap-3">
      <div className="w-24 shrink-0">
        <Input
          id="custom-interval-value"
          label="Every"
          type="number"
          min={1}
          max={CUSTOM_INTERVAL_MAX[value.unit]}
          value={value.value}
          onChange={handleValueChange}
          onBlur={handleBlur}
          error={error}
          aria-invalid={error ? true : undefined}
          size="small"
          wrapperClassName="[&_[data-slot=input-error]]:whitespace-nowrap"
        />
      </div>
      <div className="w-40 min-w-0 shrink">
        <Select
          id="custom-interval-unit"
          label="Interval"
          size="small"
          value={value.unit}
          onValueChange={handleUnitChange}
          options={[
            { label: "Minutes", value: "minutes" },
            { label: "Hours", value: "hours" },
            { label: "Days", value: "days" },
          ]}
        />
      </div>
    </div>
  );
}
