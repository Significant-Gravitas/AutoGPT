import type { TaskView } from "@/app/api/__generated__/models/taskView";
import { useEffect, useRef, useState, type MutableRefObject } from "react";
import type { TurnStatsMap } from "../../helpers/convertChatSessionToUiMessages";
import type { JumpToMessage } from "../ChatMessagesContainer/components/VirtualTranscript/useVirtualTranscript";
import { useTaskJumpHighlight } from "../ExpertTaskCard/useTaskJumpHighlight";
import { focusQuietly, locateTask, whenOnScreen } from "./jumpTargets";
import type { TaskPlacement } from "./placement";
import type { ChatRow } from "./rowFacts";

// A chat keeps at most 2,000 older messages, 50 to a page.
const MAX_PAGES = 40;

interface Target {
  view: TaskView;
  toStart: boolean;
  pages: number;
  /** How many rows there were when the last page was asked for. */
  askedAt: number | null;
}

interface Args {
  rows: ChatRow[];
  sessionId: string;
  turnStats?: TurnStatsMap;
  placement: TaskPlacement;
  jumpRef: MutableRefObject<JumpToMessage | null>;
  hasMore: boolean;
  isLoadingMore: boolean;
  onLoadMore?: () => void;
}

/** Scrolls to a task's card, and to the message it started from, paging
 *  older messages in until they are there, then marks both for a moment
 *  and moves focus to the card. */
export function useTaskJump({
  rows,
  sessionId,
  turnStats,
  placement,
  jumpRef,
  hasMore,
  isLoadingMore,
  onLoadMore,
}: Args) {
  const { highlight } = useTaskJumpHighlight();
  const [target, setTarget] = useState<Target | null>(null);
  const stopLooking = useRef<() => void>(() => {});

  useEffect(() => () => stopLooking.current(), []);

  useEffect(() => {
    if (!target) return;
    const found = locateTask(target.view, {
      rows,
      sessionId,
      turnStats,
      placement,
    });
    const missing = !found.card || (target.toStart && found.needsStart);
    if (missing && hasMore && onLoadMore && target.pages < MAX_PAGES) {
      if (isLoadingMore || target.askedAt === rows.length) return;
      setTarget({ ...target, pages: target.pages + 1, askedAt: rows.length });
      onLoadMore();
      return;
    }
    setTarget(null);
    const rowId = (target.toStart ? found.start : null) ?? found.card;
    if (rowId && rowId !== "trailing") jumpRef.current?.(rowId);
    stopLooking.current();
    stopLooking.current = whenOnScreen(
      target.view.id,
      target.toStart ? found.start : null,
      (start, card) => {
        (start ?? card)?.scrollIntoView({
          block: "center",
          behavior: scrollBehavior(),
        });
        highlight([start, card]);
        focusQuietly(card ?? start);
      },
    );
  }, [
    target,
    rows,
    sessionId,
    turnStats,
    placement,
    jumpRef,
    hasMore,
    isLoadingMore,
    onLoadMore,
    highlight,
  ]);

  return function jump(view: TaskView, toStart: boolean) {
    setTarget({ view, toStart, pages: 0, askedAt: null });
  };
}

function scrollBehavior(): ScrollBehavior {
  const reduce = window.matchMedia?.("(prefers-reduced-motion: reduce)");
  return reduce?.matches ? "auto" : "smooth";
}
