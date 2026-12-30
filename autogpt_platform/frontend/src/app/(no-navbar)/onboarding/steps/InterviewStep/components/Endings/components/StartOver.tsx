"use client";

import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { useState } from "react";

interface Props {
  // A call is on offer to the person.
  canCall: boolean;
  // Something the person said is kept, which a new interview replaces.
  hasKept: boolean;
  isDisabled: boolean;
  // Why the server refused the last start-over; the ending above stays.
  failure?: string | null;
  // A word about the ways on that are not offered, such as calls once the
  // person's voice time is used up.
  note?: string | null;
  onOpen: () => void;
  onCallAgain: () => void;
  onTypeInstead: () => void;
}

// A quiet way to do the interview over, under its ending.
export function StartOver({
  canCall,
  hasKept,
  isDisabled,
  failure = null,
  note = null,
  onOpen,
  onCallAgain,
  onTypeInstead,
}: Props) {
  const [isOpen, setIsOpen] = useState(false);

  function handleOpen() {
    setIsOpen(true);
    onOpen();
  }

  const refused = failure ? (
    <Text variant="small" tone="error" role="alert" align="center">
      {failure}
    </Text>
  ) : null;

  const notice = note ? (
    <Text variant="small" tone="secondary" role="status" align="center">
      {note}
    </Text>
  ) : null;

  const link = (
    <Button
      variant="link"
      size="small"
      disabled={isDisabled}
      onClick={handleOpen}
    >
      Start over
    </Button>
  );

  const ways = (
    <div
      role="group"
      aria-label="Start over"
      className="flex flex-col items-center gap-2"
    >
      {refused}
      {notice}
      {hasKept && (
        <Text variant="small" tone="muted" align="center">
          Your plan is rebuilt from the new conversation.
        </Text>
      )}
      <div className="flex flex-wrap items-center justify-center gap-2">
        {canCall && (
          <Button
            variant="secondary"
            size="small"
            disabled={isDisabled}
            onClick={onCallAgain}
          >
            Call again
          </Button>
        )}
        <Button
          variant="secondary"
          size="small"
          disabled={isDisabled}
          onClick={onTypeInstead}
        >
          Type instead
        </Button>
        <Button
          variant="ghost"
          size="small"
          disabled={isDisabled}
          onClick={() => setIsOpen(false)}
        >
          Never mind
        </Button>
      </div>
    </div>
  );

  if (!isOpen) {
    return (
      <div className="flex flex-col items-center gap-2">
        {refused}
        {notice}
        {link}
      </div>
    );
  }

  return ways;
}
