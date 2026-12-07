import type { TaskView } from "@/app/api/__generated__/models/taskView";
import { useEffect, useRef, useState, type MutableRefObject } from "react";
import type { TurnStatsMap } from "../../helpers/convertChatSessionToUiMessages";
import type { JumpToMessage } from "../ChatMessagesContainer/components/VirtualTranscript/useVirtualTranscript";
import { useTaskJumpHighlight } from "../ExpertTaskCard/useTaskJumpHighlight";
import {
  focusQuietly,
  nextJumpStep,
  whenOnScreen,
  type JumpTarget,
} from "./jumpTargets";
import type { TaskPlacement } from "./placement";
import type { ChatRow } from "./rowFacts";

interface Args {
  rows: ChatRow[];
  sessionId: string;
  turnStats?: TurnStatsMap;
  placement: TaskPlacement;
  jumpRef: MutableRefObject<JumpToMessage | null>;
  releaseScroll: MutableRefObject<(() => void) | null>;
  hasMore: boolean;
  isLoadingMore: boolean;
  onLoadMore?: () => void;
}

/** Scrolls to a task's card, and to the message it started from, paging
 *  older messages in until they are there, then marks both for a moment
 *  and moves focus to the card. The chat lets go of its end first, so new
 *  content does not pull it back down. */
export function useTaskJump(args: Args) {
  const { rows, sessionId, turnStats, placement, jumpRef, releaseScroll } =
    args;
  const { hasMore, isLoadingMore, onLoadMore } = args;
  const { jumpTo } = useTaskJumpHighlight();
  const target = useRef<JumpTarget | null>(null);
  // Bumped by each jump, so the effect below takes it up.
  const [request, setRequest] = useState(0);
  const stopLooking = useRef<() => void>(() => {});

  useEffect(() => () => stopLooking.current(), []);

  useEffect(() => {
    const current = target.current;
    if (!current) return;
    const where = { rows, sessionId, turnStats, placement };
    const step = nextJumpStep(current, where, {
      hasMore,
      isLoadingMore,
      canPage: Boolean(onLoadMore),
    });
    if (step.kind === "wait") return;
    if (step.kind === "page") {
      // The chat's loader is async: its promise is not a clean-up.
      void onLoadMore?.();
      return;
    }
    target.current = null;
    releaseScroll.current?.();
    if (step.rowId && step.rowId !== "trailing") jumpRef.current?.(step.rowId);
    stopLooking.current();
    stopLooking.current = whenOnScreen(
      current.view.id,
      step.start,
      (el, card) => {
        releaseScroll.current?.();
        jumpTo([el, card]);
        focusQuietly(card ?? el);
      },
    );
  }, [
    request,
    rows,
    sessionId,
    turnStats,
    placement,
    jumpRef,
    releaseScroll,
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
