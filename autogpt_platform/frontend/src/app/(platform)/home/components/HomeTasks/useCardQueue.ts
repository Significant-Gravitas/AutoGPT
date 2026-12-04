import { useState } from "react";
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
import { useCardAnswers, without } from "./useCardAnswers";
import { useCardShown } from "./useCardShown";
import { useConfirmation } from "./useConfirmation";
import type { AutoFocus } from "./useFocusOnMount";

/** Focus goes to the heading once no card is left to land on. */
export const FOCUS_HEADING = "heading";

interface Front {
  /** The card in front. Pinned once shown, so a feed read that ranks
   *  another card first never swaps it under the person. */
  id: string | null;
  /** Where focus goes next: a card's id, or the heading. */
  focus: { id: string; mode: AutoFocus } | null;
}

/** One card at a time: what is open, which one shows, what was answered or
 *  skipped here, what the person ticked and sent on each card, and the
 *  short confirmation after an answer. */
export function useCardQueue(
  cards: HomeTaskCardView[],
  callbacks: HomeTasksCallbacks,
  /** Something else leads Home (the trial receipt): no card is on screen,
   *  so none is reported shown until it goes. */
  { isCovered = false }: { isCovered?: boolean } = {},
) {
  const [answered, setAnswered] = useState<Record<string, string>>({});
  const [skipped, setSkipped] = useState<string[]>([]);
  const [unticked, setUnticked] = useState<Record<string, string[]>>({});
  const [front, setFront] = useState<Front>({ id: null, focus: null });
  const [shownId, setShownId] = useState<string | null>(null);
  const { confirmation, show } = useConfirmation();
  const answers = useCardAnswers();

  const open = getOpenCards(cards, answered, skipped);
  const current = open.find((card) => card.id === front.id) ?? open[0] ?? null;

  // Another card came to the front without the person moving: pin it. If
  // the one before it went because it was answered somewhere else, say so,
  // as an answer here would, and give focus that fell with it to the card
  // that took its place.
  if ((current?.id ?? null) !== shownId) {
    setShownId(current?.id ?? null);
    const left = cards.find((card) => card.id === shownId);
    const leftElsewhere = Boolean(left?.answered && !answered[left.id]);
    if (left?.answered && leftElsewhere) show(left.answered);
    if (leftElsewhere || (current && current.id !== front.id)) {
      setFront((prev) => ({
        id: current?.id ?? null,
        focus: leftElsewhere
          ? { id: current?.id ?? FOCUS_HEADING, mode: "if-lost" }
          : prev.focus,
      }));
    }
  }

  useCardShown(isCovered ? null : current, callbacks.onCardShown);

  // The front moves on only when the answered card is the one in front: an
  // answer that lands after the person stepped away, or one given in an
  // Expert's sheet, leaves them where they are. From a sheet, focus stays
  // in the sheet.
  function markAnswered(
    card: HomeTaskCardView,
    text: string,
    next: string,
    fromSheet: boolean,
  ) {
    setAnswered((prev) => ({ ...prev, [card.id]: text }));
    setUnticked((prev) => without(prev, card.id));
    show(text);
    setFront((prev) =>
      prev.id !== card.id
        ? prev
        : {
            id: next || null,
            focus: fromSheet
              ? null
              : { id: next || FOCUS_HEADING, mode: "always" },
          },
    );
  }

  // The next card is the one after this in the list as it stood when the
  // answer was given, so a slow answer never jumps to another place.
  function settle(
    card: HomeTaskCardView,
    text: string,
    answer: HomeTaskAnswer,
    { keep = false, fromSheet = false } = {},
  ): Promise<string | null> | null {
    const next = nextCardAfter(card, open)?.id ?? "";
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
            `Answered: ${choice.label}`,
            answer(card.id, choice.id),
            {
              fromSheet,
            },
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
        callbacks.onSkip(card.id);
        const next = nextCardAfter(card, open);
        setSkipped((prev) => [...prev.filter((id) => id !== card.id), card.id]);
        show("Moved to the back. It still needs you.");
        setFront({
          id: next?.id ?? null,
          focus: next ? { id: next.id, mode: "always" } : null,
        });
      },
    };
  }

  function focusFor(id: string): AutoFocus {
    return front.focus?.id === id ? front.focus.mode : null;
  }

  return {
    open,
    current,
    doneCount: getDoneCount(cards, answered),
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
    isSkipped: (card: HomeTaskCardView) =>
      Boolean(card.skipped) || skipped.includes(card.id),
  };
}
