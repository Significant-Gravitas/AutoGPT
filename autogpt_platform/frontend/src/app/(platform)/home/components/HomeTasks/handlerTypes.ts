// How a card on the tasks Home is answered: the callbacks the page gives
// HomeTasks, and the handlers each card is bound to.

import type {
  HomeFinishedTaskView,
  HomeScheduledTaskView,
  HomeTaskCardView,
  HomeTaskChoice,
  HomeTaskIdeaView,
  HomeTaskStarterView,
  HomeWorkingTaskView,
} from "./types";

/** What became of an answer sent from a card: it landed, the card was
 *  answered somewhere else first, or it failed and the card stays. */
export type HomeTaskAnswerOutcome =
  | { kind: "done"; text?: string }
  | { kind: "elsewhere" }
  | { kind: "failed"; message: string };

/** A callback that answers a card. Returning nothing answers it at once;
 *  returning the request keeps the card, busy, until it settles. */
export type HomeTaskAnswer = Promise<HomeTaskAnswerOutcome> | void;

/** Where a card stands among the open cards, as the queue has them. */
export interface HomeTaskCardPlace {
  /** 0-based, skipped cards at the back. */
  position: number;
  /** How many cards are open. */
  total: number;
}

export interface HomeTasksCallbacks {
  onAnswerApprovals: (
    cardId: string,
    approvedIds: string[],
    declinedIds: string[],
  ) => HomeTaskAnswer;
  onAnswerQuestion?: (cardId: string, choiceId: string) => HomeTaskAnswer;
  /** A custom action; returning nothing keeps the card. */
  onCardAction?: (cardId: string, actionId: string) => HomeTaskAnswer;
  onNextStep?: (cardId: string, accept: boolean) => HomeTaskAnswer;
  /** The card at the front changed: it is on screen now. */
  onCardShown?: (card: HomeTaskCardView, place: HomeTaskCardPlace) => void;
  onOpenFile?: (cardId: string, fileId: string) => void;
  onSkip: (cardId: string, place: HomeTaskCardPlace) => void;
  onOpenInChat: (card: HomeTaskCardView) => void;
  onStartIdea: (idea: HomeTaskIdeaView) => void;
  onAnotherIdea: () => void;
  onOpenExpert?: (expertId: string | null) => void;
  onMessageExpert?: (expertId: string | null) => void;
  onOpenFinished?: () => void;
  onOpenFinishedTask?: (task: HomeFinishedTaskView) => void;
  onOpenScheduledTask?: (task: HomeScheduledTaskView) => void;
  /** A teammate's working task, from their sheet. */
  onOpenWorkingTask?: (task: HomeWorkingTaskView) => void;
  onAcceptStarter: (starter: HomeTaskStarterView) => void;
}

/** What the page holds for a card while the person works on it, so none
 *  of it is lost when the card leaves the front and comes back, or is
 *  answered from an Expert's sheet. */
export interface HomeTaskCardState {
  /** The button whose answer is on its way, if one is. */
  busyKey: string | null;
  /** Why the last answer from this card did not land; the card stays. */
  error: string | null;
  /** Parts of a grouped approval the person unticked. */
  unticked: string[];
}

/** What a card can do, bound by HomeTasks to the callbacks and its own
 *  answered and skipped state. An answer sent while one is on its way
 *  from the same card is dropped. */
export interface HomeTaskCardHandlers {
  stateOf: (card: HomeTaskCardView) => HomeTaskCardState;
  setUnticked: (card: HomeTaskCardView, ids: string[]) => void;
  answerApprovals: (
    card: HomeTaskCardView,
    key: string,
    approvedIds: string[],
    declinedIds: string[],
    confirmation: string,
  ) => void;
  answerQuestion: (card: HomeTaskCardView, choice: HomeTaskChoice) => void;
  runAction: (
    card: HomeTaskCardView,
    key: string,
    actionId: string,
    confirmation?: string,
  ) => void;
  answerNextStep: (card: HomeTaskCardView, accept: boolean) => void;
  openFile: (card: HomeTaskCardView, fileId: string) => void;
  openInChat: (card: HomeTaskCardView) => void;
  skip: (card: HomeTaskCardView) => void;
}
