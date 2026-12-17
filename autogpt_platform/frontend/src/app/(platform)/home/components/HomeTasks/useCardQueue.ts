import { useState } from "react";
import {
  ANSWERED_ELSEWHERE,
  getDoneCount,
  getOpenCards,
  needsAnswer,
  nextCardAfter,
  placeOf,
} from "./helpers";
import { answeredSince } from "./teamHelpers";
import type { HomeTaskCardView } from "./types";
import type {
  HomeTaskAnswer,
  HomeTaskCardHandlers,
  HomeTasksCallbacks,
} from "./handlerTypes";
import { useCardAnswers, without } from "./useCardAnswers";
import { useConfirmation } from "./useConfirmation";
import { FOCUS_HEADING, useFrontCard } from "./useFrontCard";

/** The open cards: the decisions under Needs you, one at a time, and the
 *  results under Ready for you, all at once. What was answered or skipped
 *  here, what the person ticked and sent on each card, and the short
 *  confirmation after an answer. */
export function useCardQueue(
  cards: HomeTaskCardView[],
  callbacks: HomeTasksCallbacks,
) {
  const [answered, setAnswered] = useState<Record<string, string>>({});
  // When each answer from this page landed, to tell it from the feed's.
  const [answeredAt, setAnsweredAt] = useState<Record<string, number>>({});
  const [skipped, setSkipped] = useState<string[]>([]);
  const [unticked, setUnticked] = useState<Record<string, string[]>>({});
  const { confirmation, show } = useConfirmation();
  const answers = useCardAnswers();
  const waiting = getOpenCards(cards, answered, skipped);
  const decisions = waiting.filter(needsAnswer);
  const results = waiting.filter((card) => !needsAnswer(card));
  // Needs first, as the page shows them: a card's place in the events.
  const open = [...decisions, ...results];
  const asks = cards.filter(needsAnswer);
  const isSkipped = (card: HomeTaskCardView) =>
    Boolean(card.skipped) || skipped.includes(card.id);
  const { current, setFront, focusFor } = useFrontCard(
    asks,
    decisions,
    answered,
    show,
  );

  // The front moves on only when the answered card is the one in front: an
  // answer that lands after the person stepped away, or one given in an
  // Expert's sheet, leaves them where they are. From a sheet, focus stays
  // in the sheet. A result answered here leaves Ready for you, and focus
  // goes to the next result, else the heading.
  function markAnswered(
    card: HomeTaskCardView,
    text: string,
    next: string,
    fromSheet: boolean,
  ) {
    setAnswered((prev) => ({ ...prev, [card.id]: text }));
    setAnsweredAt((prev) => ({ ...prev, [card.id]: Date.now() }));
    setUnticked((prev) => without(prev, card.id));
    show(text);
    const focus = fromSheet
      ? null
      : { id: next || FOCUS_HEADING, mode: "always" as const };
    if (!needsAnswer(card)) {
      setFront((prev) => ({ ...prev, focus: focus ?? prev.focus }));
      return;
    }
    setFront((prev) =>
      prev.id !== card.id ? prev : { id: next || null, focus },
    );
  }

  // The next card is the one after this in its section as it stood when
  // the answer was given, so a slow answer never jumps to another place.
  function settle(
    card: HomeTaskCardView,
    text: string,
    answer: HomeTaskAnswer,
    { keep = false, fromSheet = false } = {},
  ): Promise<string | null> | null {
    const section = needsAnswer(card) ? decisions : results;
    const next = nextCardAfter(card, section)?.id ?? "";
    if (!answer) {
      if (!keep) markAnswered(card, text, next, fromSheet);
      return null;
    }
    return answer.then((outcome) => {
      if (outcome.kind === "failed") return outcome.message;
      const said =
        outcome.kind === "elsewhere"
          ? ANSWERED_ELSEWHERE
          : (outcome.text ?? text);
      markAnswered(card, said, next, fromSheet);
      return null;
    });
  }

  function handlersFor(fromSheet: boolean): HomeTaskCardHandlers {
    return {
      stateOf: (card) => ({
        busyKey: answers.busyKeyOf(card.id),
        error: answers.errorOf(card.id),
        unticked: unticked[card.id] ?? [],
      }),
      setUnticked(card, ids) {
        setUnticked((prev) => ({ ...prev, [card.id]: ids }));
      },
      answerApprovals(card, key, approvedIds, declinedIds, text) {
        void answers.run(card.id, key, () =>
          settle(
            card,
            text,
            callbacks.onAnswerApprovals(card.id, approvedIds, declinedIds),
            { fromSheet },
          ),
        );
      },
      answerQuestion(card, choice) {
        const answer = callbacks.onAnswerQuestion;
        // Nothing here can answer it, so it stays for the chat.
        if (!answer) return;
        void answers.run(card.id, `choice-${choice.id}`, () =>
          settle(
            card,
            `${card.expert.name} has your answer: “${choice.label}”.`,
            answer(card.id, choice.id),
            { fromSheet },
          ),
        );
      },
      runAction(card, key, actionId, text = "") {
        void answers.run(card.id, key, () =>
          settle(card, text, callbacks.onCardAction?.(card.id, actionId), {
            keep: true,
            fromSheet,
          }),
        );
      },
      answerNextStep(card, accept) {
        const text = accept
          ? `${card.expert.name} is on it.`
          : "Not now. It stays in finished work.";
        void answers.run(card.id, accept ? "accept" : "decline", () =>
          settle(card, text, callbacks.onNextStep?.(card.id, accept), {
            fromSheet,
          }),
        );
      },
      openFile(card, fileId) {
        callbacks.onOpenFile?.(card.id, fileId);
      },
      openInChat(card) {
        callbacks.onOpenInChat(card);
      },
      skip(card) {
        callbacks.onSkip(card.id, placeOf(card, open));
        const next = nextCardAfter(card, decisions);
        setSkipped((prev) => [...prev.filter((id) => id !== card.id), card.id]);
        show("Moved to the back. It still needs you.");
        setFront({
          id: next?.id ?? null,
          focus: next ? { id: next.id, mode: "always" } : null,
        });
      },
    };
  }

  return {
    /** Every open card, needs first. */
    open,
    decisions,
    results,
    current,
    /** Asks answered, here or elsewhere: the stepper's "N done". */
    doneCount: getDoneCount(asks, answered),
    /** The asks answered here since the feed was read at *readAt*, with
     *  what each answer said: their Experts carry on with them. */
    answeredSince: (readAt: number | undefined) =>
      answeredSince(cards, answered, answeredAt, readAt),
    confirmation,
    handlers: handlersFor(false),
    sheetHandlers: handlersFor(true),
    focusFor,
    /** A stepper chip keeps focus on itself; a pick from the list of all
     *  cards, whose trigger may leave with the card, takes it to the card.
     *  Picking the card already in front changes nothing, focus included. */
    select(id: string, { focusCard = false } = {}) {
      setFront((prev) =>
        prev.id === id
          ? prev
          : { id, focus: focusCard ? { id, mode: "always" } : null },
      );
    },
    isSkipped,
  };
}
