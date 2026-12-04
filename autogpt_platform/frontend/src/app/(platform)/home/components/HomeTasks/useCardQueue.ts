import { useEffect, useState } from "react";
import { getDoneCount, getOpenCards } from "./helpers";
import type {
  HomeTaskCardHandlers,
  HomeTaskCardView,
  HomeTasksCallbacks,
} from "./types";

const CONFIRMATION_MS = 4_000;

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

  const open = getOpenCards(cards, answered, skipped);
  const current = open.find((card) => card.id === currentId) ?? open[0] ?? null;

  useEffect(() => {
    if (!confirmation) return;
    const timer = window.setTimeout(
      () => setConfirmation(null),
      CONFIRMATION_MS,
    );
    return () => window.clearTimeout(timer);
  }, [confirmation]);

  function moveOn(card: HomeTaskCardView, nextOpen: HomeTaskCardView[]) {
    const index = open.findIndex((item) => item.id === card.id);
    const rest = nextOpen.filter((item) => item.id !== card.id);
    const nextId = (rest[index] ?? rest[0])?.id ?? null;
    setCurrentId(nextId);
    setFocusId(nextId);
  }

  function markAnswered(card: HomeTaskCardView, text: string) {
    const next = { ...answered, [card.id]: text };
    setAnswered(next);
    setConfirmation(text);
    moveOn(card, getOpenCards(cards, next, skipped));
  }

  const handlers: HomeTaskCardHandlers = {
    answerApprovals(card, approvedIds, declinedIds, text) {
      callbacks.onAnswerApprovals(card.id, approvedIds, declinedIds);
      markAnswered(card, text);
    },
    answerQuestion(card, choice) {
      callbacks.onAnswerQuestion?.(card.id, choice.id);
      markAnswered(card, `Answered: ${choice.label}`);
    },
    runAction(card, actionId) {
      callbacks.onCardAction?.(card.id, actionId);
    },
    answerNextStep(card, accept) {
      callbacks.onNextStep?.(card.id, accept);
      markAnswered(
        card,
        accept
          ? `${card.expert.name} is on it.`
          : "Not now. It stays in finished work.",
      );
    },
    openFile(card, fileId) {
      callbacks.onOpenFile?.(card.id, fileId);
    },
    openInChat(card) {
      callbacks.onOpenInChat(card);
    },
    skip(card) {
      callbacks.onSkip(card.id);
      const next = [...skipped.filter((id) => id !== card.id), card.id];
      setSkipped(next);
      setConfirmation("Moved to the back. It still needs you.");
      moveOn(card, getOpenCards(cards, answered, next));
    },
  };

  return {
    open,
    current,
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
