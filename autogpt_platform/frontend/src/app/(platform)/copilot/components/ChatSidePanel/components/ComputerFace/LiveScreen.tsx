"use client";

import { ArrowShrink01Icon } from "@hugeicons/core-free-icons";
import { AnimatePresence, domMax, LazyMotion, m } from "framer-motion";
import { useEffect } from "react";
import { Button } from "@/components/atoms/Button/Button";
import {
  DesktopStreamPreview,
  type DesktopStreamValue,
} from "@/components/contextual/OutputRenderers/renderers/DesktopStreamRenderer";
import { duration, ease } from "@/components/styles/motion";
import { isKey } from "@/lib/keyboard";
import { cn } from "@/lib/utils";

interface Props {
  stream: DesktopStreamValue;
  /** Lifted over the page as a large window instead of sitting in the card. */
  expanded: boolean;
  onCollapse: () => void;
}

/** The computer's live screen. It sits in the card's own frame, and grows
 *  out of it into a large window over the page when expanded: one frame
 *  that moves, so the stream never reloads on the way. */
export function LiveScreen({ stream, expanded, onCollapse }: Props) {
  useEffect(() => {
    if (!expanded) return;
    function onKeyDown(event: KeyboardEvent) {
      if (isKey(event, "Escape")) onCollapse();
    }
    document.addEventListener("keydown", onKeyDown);
    return () => document.removeEventListener("keydown", onKeyDown);
  }, [expanded, onCollapse]);

  return (
    <LazyMotion features={domMax} strict>
      <AnimatePresence>
        {expanded && (
          <m.button
            type="button"
            aria-label="Close the large view"
            onClick={onCollapse}
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            transition={{ duration: duration.base, ease: ease.out }}
            className="fixed inset-0 z-overlay cursor-default bg-scrim/40"
          />
        )}
      </AnimatePresence>
      {/* Holds the screen's place in the card while it is lifted out. */}
      <div className="aspect-video w-full rounded-xl bg-surface-muted">
        <m.div
          layout
          data-testid="session-desktop-stream"
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          transition={{ duration: duration.slow, ease: ease.emphasized }}
          className={cn(
            "overflow-hidden",
            expanded
              ? "fixed inset-0 z-overlay m-auto aspect-video w-[min(90vw,calc(85vh*16/9))] rounded-2xl shadow-2xl"
              : "relative size-full rounded-xl",
          )}
        >
          <DesktopStreamPreview value={stream} bare />
          {expanded && (
            <Button
              variant="secondary"
              size="icon-bar"
              shape="soft"
              leadingIcon={ArrowShrink01Icon}
              aria-label="Back to the panel"
              onClick={onCollapse}
              className="absolute top-3 right-3"
            />
          )}
        </m.div>
      </div>
    </LazyMotion>
  );
}
