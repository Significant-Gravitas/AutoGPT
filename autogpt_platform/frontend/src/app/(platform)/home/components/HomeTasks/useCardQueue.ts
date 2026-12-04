import { useEffect, useState } from "react";
import {
  ANSWERED_ELSEWHERE,
  getDoneCount,
  getOpenCards,
  nextCardAfter,
} from "./helpers";
import type {
  HomeTaskAnswer,
  HomeTaskCardHandlers,
  HomeTaskCardView,
  HomeTasksCallbacks,
} from "./types";
import { useCardShown } from "./useCardShown";

const CONFIRMATION_MS = 4_000;
/** Focus goes to the heading once no card is left to land on. */
export const FOCUS_HEADING = "heading";

/** One card at a time: what is open, which one shows, what was answered or
 *  skipped here, and the short confirmation after an answer. */
export function useCardQueue(
  cards: HomeTaskCardView[],
  callbacks: HomeTasksCallbacks,
) {
  const [answered, setAnswered] = useState<Record<string, string>>({});
  const [skipped, setSkipped] = useState<string[]>([]);
  const [currentId, setCurrentId] = useState<string | null>(null);
  const [confirmation, setConfirmation] = useState<string | null>(null);
  const [focusId, setFocusId] = useState<string | null>(null);
  const [shownId, setShownId] = useState<string | null>(null);

  const open = getOpenCards(cards, answered, skipped);
  const current = open.find((card) => card.id === currentId) ?? open[0] ?? null;

  // The card in front went away because it was answered somewhere else:
  // say so, as an answer here would.
  if ((current?.id ?? null) !== shownId) {
    setShownId(current?.id ?? null);
    const left = cards.find((card) => card.id === shownId);
    if (left?.answered && !answered[left.id]) setConfirmation(left.answered);
  }

  useCardShown(current, callbacks.onCardShown);

  useEffect(() => {
    if (!confirmation) return;
    const timer = window.setTimeout(
      () => setConfirmation(null),
      CONFIRMATION_MS,
    );
    return () => window.clearTimeout(timer);
  }, [confirmation]);

  function markAnswered(card: HomeTaskCardView, text: string, next: string) {
    setAnswered((prev) => ({ ...prev, [card.id]: text }));
    setConfirmation(text);
    setCurrentId(next || null);
    setFocusId(next || FOCUS_HEADING);
  }

  // The next card is the one after this in the list as it stood when the
  // answer was given, so a slow answer never jumps to another place.
  async function settle(
    card: HomeTaskCardView,
    text: string,
    answer: HomeTaskAnswer,
    { keepWithoutAnswer = false } = {},
  ): Promise<string | null> {
    const next = nextCardAfter(card, open)?.id ?? "";
    if (!answer) {
      if (!keepWithoutAnswer) markAnswered(card, text, next);
      return null;
    }
    const outcome = await answer;
    if (outcome.kind === "failed") return outcome.message;
    const said =
      outcome.kind === "elsewhere"
        ? ANSWERED_ELSEWHERE
        : (outcome.text ?? text);
    markAnswered(card, said, next);
    return null;
  }

  const handlers: HomeTaskCardHandlers = {
    answerApprovals(card, approvedIds, declinedIds, text) {
      const answer = callbacks.onAnswerApprovals(
        card.id,
        approvedIds,
        declinedIds,
      );
      return settle(card, text, answer);
    },
    answerQuestion(card, choice) {
      const answer = callbacks.onAnswerQuestion?.(card.id, choice.id);
      return settle(card, `Answered: ${choice.label}`, answer);
    },
    runAction(card, actionId, text = "") {
      const answer = callbacks.onCardAction?.(card.id, actionId);
      return settle(card, text, answer, { keepWithoutAnswer: true });
    },
    answerNextStep(card, accept) {
      const answer = callbacks.onNextStep?.(card.id, accept);
      const text = accept
        ? `${card.expert.name} is on it.`
        : "Not now. It stays in finished work.";
      return settle(card, text, answer);
    },
    openFile(card, fileId) {
      callbacks.onOpenFile?.(card.id, fileId);
    },
    openInChat(card) {
      callbacks.onOpenInChat(card);
    },
    skip(card) {
      callbacks.onSkip(card.id);
      const next = nextCardAfter(card, open);
      setSkipped((prev) => [...prev.filter((id) => id !== card.id), card.id]);
      setConfirmation("Moved to the back. It still needs you.");
      setCurrentId(next?.id ?? null);
      setFocusId(next?.id ?? null);
    },
  };

  return {
    open,
    current,
    answered,
    doneCount: getDoneCount(cards, answered),
    confirmation,
    handlers,
    focusId,
    select(id: string) {
      setFocusId(null);
      setCurrentId(id);
    },
    isSkipped: (card: HomeTaskCardView) =>
      Boolean(card.skipped) || skipped.includes(card.id),
  };
}
