"use client";

import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";
import { LEVEL_STEPS } from "../audioGraph";
import type { MicCheckStatus } from "../useMicCheck";

interface Props {
  status: MicCheckStatus;
  // How loud the microphone is, in the meter's steps.
  level: number;
  onTryAgain: () => void;
  onTypeInstead: () => void;
  onCancel: () => void;
}

const STEPS = Array.from({ length: LEVEL_STEPS }, (_, step) => step);

// The microphone check before a call, after one that heard nothing.
export function MicCheck({
  status,
  level,
  onTryAgain,
  onTypeInstead,
  onCancel,
}: Props) {
  if (status === "unheard") {
    return (
      <div className="flex w-full max-w-md flex-col items-center gap-4">
        <Text variant="body" align="center" role="status">
          We still can&apos;t hear you.
        </Text>
        <div className="flex flex-wrap items-center justify-center gap-3">
          <Button variant="primary" size="large" onClick={onTryAgain}>
            Try again
          </Button>
          <Button variant="ghost" size="large" onClick={onTypeInstead}>
            Type instead
          </Button>
        </div>
      </div>
    );
  }

  return (
    <div className="flex w-full max-w-md flex-col items-center gap-4">
      <Text variant="body" align="center" role="status">
        Say hi so we know we can hear you.
      </Text>
      <div
        role="meter"
        aria-label="Microphone level"
        aria-valuemin={0}
        aria-valuemax={LEVEL_STEPS}
        aria-valuenow={level}
        className="flex h-6 items-end gap-1"
      >
        {STEPS.map((step) => (
          <span
            key={step}
            data-filled={step < level}
            className={cn(
              "w-2 rounded-full motion-safe:transition-colors",
              ["h-2", "h-3", "h-4", "h-5", "h-6"][step],
              step < level ? "bg-brand" : "bg-border-base",
            )}
          />
        ))}
      </div>
      <Button variant="ghost" size="small" onClick={onCancel}>
        Cancel
      </Button>
    </div>
  );
}
