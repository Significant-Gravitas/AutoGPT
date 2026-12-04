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
  const { jumpTo } = useTaskJumpHighlight();
  const target = useRef<Target | null>(null);
  // Bumped by each jump, so the effect below takes it up.
  const [request, setRequest] = useState(0);
  const stopLooking = useRef<() => void>(() => {});

  useEffect(() => () => stopLooking.current(), []);

  useEffect(() => {
    const current = target.current;
    if (!current) return;
    const found = locateTask(current.view, {
      rows,
      sessionId,
      turnStats,
      placement,
    });
    const missing = !found.card || (current.toStart && found.needsStart);
    if (missing && hasMore && onLoadMore && current.pages < MAX_PAGES) {
      if (isLoadingMore || current.askedAt === rows.length) return;
      current.pages += 1;
      current.askedAt = rows.length;
      onLoadMore();
      return;
    }
    target.current = null;
    const start = current.toStart ? found.start : null;
    const rowId = start ?? found.card;
    if (rowId && rowId !== "trailing") jumpRef.current?.(rowId);
    stopLooking.current();
    stopLooking.current = whenOnScreen(current.view.id, start, (el, card) => {
      jumpTo([el, card]);
      focusQuietly(card ?? el);
    });
  }, [
    request,
    rows,
    sessionId,
    turnStats,
    placement,
    jumpRef,
    hasMore,
    isLoadingMore,
    onLoadMore,
    jumpTo,
  ]);

  return function jump(view: TaskView, toStart: boolean) {
    target.current = { view, toStart, pages: 0, askedAt: null };
    setRequest((count) => count + 1);
  };
}
