"use client";

import { Text } from "@/components/atoms/Text/Text";
import { RunDetailCard } from "../../RunDetailCard/RunDetailCard";

interface Props {
  /** Null while that isn't known yet. */
  lostLogin: boolean | null;
}

export function StoppedTriggerCard({ lostLogin }: Props) {
  return (
    <RunDetailCard title="Trigger Status">
      <div className="flex flex-col gap-2">
        <Text variant="large" weight="medium" tone="danger">
          Stopped
        </Text>
        <Text variant="body">{describeStop(lostLogin)}</Text>
      </div>
    </RunDetailCard>
  );
}

function describeStop(lostLogin: boolean | null) {
  if (lostLogin === null) return "This trigger has stopped.";
  return lostLogin
    ? "This trigger stopped because the login it used was disconnected. Pick another login and save to start it again."
    : "This trigger has stopped. Save it to start it again.";
}
