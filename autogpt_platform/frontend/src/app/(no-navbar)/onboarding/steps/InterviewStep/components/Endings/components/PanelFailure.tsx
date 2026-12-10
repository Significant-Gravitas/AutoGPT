"use client";

import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { finishFailureCopy, type StartFailure } from "../../../helpers";

interface Props {
  failure: StartFailure | null;
  isLeaving: boolean;
  // The edits could not be saved: the way on without them.
  onLeaveWithoutChanges?: () => void;
}

// Under the panel's button: why the finish failed, and the way on without
// the edits.
export function PanelFailure({
  failure,
  isLeaving,
  onLeaveWithoutChanges,
}: Props) {
  if (!failure && !onLeaveWithoutChanges) return null;
  return (
    <>
      {failure && (
        <Text variant="small" tone="error" role="alert" align="center">
          {finishFailureCopy(failure)}
        </Text>
      )}
      {onLeaveWithoutChanges && (
        <Button
          variant="secondary"
          size="small"
          disabled={isLeaving}
          onClick={onLeaveWithoutChanges}
        >
          Continue without my changes
        </Button>
      )}
    </>
  );
}
