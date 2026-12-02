"use client";

import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";
import { useState } from "react";

interface Props {
  // A call is on offer to the person.
  canCall: boolean;
  // Something the person said is kept, which a new interview replaces.
  hasKept: boolean;
  isDisabled: boolean;
  // Why the server refused the last start-over; the ending above stays.
  failure?: string | null;
  // The link sits at the end of a line that wraps; the ways open on a line
  // of their own under it.
  isInline?: boolean;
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
  isInline = false,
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

  const link = (
    <Button
      variant="link"
      size={isInline ? "inline-xs" : "small"}
      className={cn(isInline && "min-h-11 min-w-11 shrink-0 justify-end")}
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
      className={cn(
        "flex flex-col items-center gap-2",
        isInline && "basis-full pt-2",
      )}
    >
      {refused}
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

  if (isInline) {
    return (
      <>
        {!isOpen && link}
        {isOpen
          ? ways
          : refused && <div className="basis-full pt-2">{refused}</div>}
      </>
    );
  }

  if (!isOpen) {
    return (
      <div className="flex flex-col items-center gap-2">
        {refused}
        {link}
      </div>
    );
  }

  return ways;
}
