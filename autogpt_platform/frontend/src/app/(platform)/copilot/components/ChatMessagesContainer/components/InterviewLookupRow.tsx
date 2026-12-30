"use client";

import { Text } from "@/components/atoms/Text/Text";
import { interviewLookupLine } from "../interviewLookups";
import type { MessagePart } from "../helpers";

interface Props {
  part: MessagePart;
}

// One quiet line for a lookup Otto made in an interview; none for a lookup
// that was refused or failed.
export function InterviewLookupRow({ part }: Props) {
  const line = interviewLookupLine(part);
  if (!line) return null;
  return (
    <div className="py-1">
      <Text variant="small" tone="muted">
        {line}
      </Text>
    </div>
  );
}
