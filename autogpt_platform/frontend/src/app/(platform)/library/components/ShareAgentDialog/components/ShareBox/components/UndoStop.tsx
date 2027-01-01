"use client";

import { ArrowTurnBackwardIcon } from "@hugeicons/core-free-icons";
import { useEffect, useRef } from "react";

import { Button } from "@/components/atoms/Button/Button";

interface Props {
  teamName: string;
  isBusy: boolean;
  isDisabled: boolean;
  onUndo: () => void;
}

/** Shares again with a team just stopped. It takes the place of the button
 *  that opened the team's menu, and with it the keyboard's place, unless the
 *  person has gone on to something else. */
export function UndoStop({ teamName, isBusy, isDisabled, onUndo }: Props) {
  const place = useRef<HTMLSpanElement>(null);
  const hasSettled = useRef(false);

  useEffect(() => {
    // A disabled button can't take the focus: the stop has to be done first.
    if (isDisabled || hasSettled.current) return;
    hasSettled.current = true;
    if (document.activeElement === document.body)
      place.current?.querySelector("button")?.focus();
  }, [isDisabled]);

  return (
    <span ref={place} className="contents">
      <Button
        variant="ghost"
        size="row"
        leadingIcon={ArrowTurnBackwardIcon}
        loading={isBusy}
        disabled={isDisabled}
        aria-label={`Undo. Share with ${teamName} again`}
        onClick={onUndo}
      >
        Undo
      </Button>
    </span>
  );
}
