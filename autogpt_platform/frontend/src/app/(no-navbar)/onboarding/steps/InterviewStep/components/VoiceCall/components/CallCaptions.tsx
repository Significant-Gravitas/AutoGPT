"use client";

import { Text } from "@/components/atoms/Text/Text";
import { HIDDEN_FROM_REPLAY } from "@/lib/replay-privacy";
import { cn } from "@/lib/utils";
import { useEffect, useRef } from "react";
import type { CaptionLine } from "../helpers";

interface Props {
  lines: CaptionLine[];
  isLive: boolean;
  // While the call runs the box takes the height the screen has left, down
  // to none, and scrolls; after it, it keeps to a fixed height.
  isFitted?: boolean;
}

// The call as it is heard, Otto's words and the person's, newest at the
// bottom. The person's words stay out of session replays. Screen readers
// leave them unread while the call is live, so nothing is read over Otto.
export function CallCaptions({ lines, isLive, isFitted = false }: Props) {
  const listRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const list = listRef.current;
    if (list) list.scrollTop = list.scrollHeight;
  }, [lines]);

  if (lines.length === 0) return null;

  return (
    <div
      ref={listRef}
      role="log"
      aria-live={isLive ? "off" : "polite"}
      aria-label="Call captions"
      className={cn(
        "flex w-full flex-col gap-2 overflow-y-auto rounded-xl border border-border-base bg-surface px-4 py-3",
        isFitted ? "min-h-0" : "max-h-64",
        HIDDEN_FROM_REPLAY,
      )}
    >
      {lines.map((line) => (
        <div key={line.id} className="flex gap-2">
          <Text
            variant="body"
            weight="medium"
            as="span"
            tone={line.who === "otto" ? "brand" : "secondary"}
            className="shrink-0"
          >
            {line.who === "otto" ? "Otto" : "You"}
          </Text>
          <Text variant="body" as="span">
            {line.text}
          </Text>
        </div>
      ))}
    </div>
  );
}
