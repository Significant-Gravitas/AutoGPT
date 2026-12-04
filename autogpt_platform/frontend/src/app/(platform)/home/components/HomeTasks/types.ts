// The view model of the tasks Home. Plain data, no API types: the data layer
// maps the API's HomeFeed and TaskView onto these.

/** Who a card, an idea or a team member belongs to. `id` null is Otto. */
export interface HomeTaskExpertView {
  id: string | null;
  name: string;
  role: string;
  avatarUrl: string | null;
}

export type HomeTaskCardKind =
  | "approvals"
  | "question"
  | "stuck"
  | "result"
  | "setup";

export interface HomeTaskFact {
  label: string;
  value: string;
}

/** A button on a card. `approve` answers the card's approvals (the ticked
 *  parts of a group), `decline` declines them all, `open_chat` opens the
 *  task's chat and `custom` calls back with its id ("connect", "retry"). */
export type HomeTaskAction =
  | { kind: "approve"; label?: string; confirmation?: string }
  | { kind: "decline"; label?: string; confirmation?: string }
  | { kind: "open_chat"; label: string }
  | { kind: "custom"; id: string; label: string; confirmation?: string };

export interface HomeTaskPreviewSection {
  /** Small heading above the paper: "The email", "Frankie's reply". */
  title?: string;
  /** Small line inside the paper: "Subject: …", "To Priya Nair, …". */
  meta?: string;
  paragraphs: string[];
}

/** One saved approval inside a grouped card. */
export interface HomeTaskApprovalPart {
  id: string;
  title: string;
  subtitle?: string;
  preview: HomeTaskPreviewSection;
}

/** Approvals of the same kind in one task and park turn. The verb makes the
 *  button say what will happen: "Send all 10", "Publish 2 of 3". */
export interface HomeTaskApprovalGroup {
  verb: string;
  pastVerb: string;
  noun: { one: string; many: string };
  parts: HomeTaskApprovalPart[];
  /** Heading of the list: "The 10 emails Max wrote". */
  listTitle: string;
  note?: string;
}

export type HomeTaskStepState = "todo" | "doing" | "done" | "failed";

export interface HomeTaskStep {
  name: string;
  state: HomeTaskStepState;
}

/** The right pane when the card is not a group of approvals. */
export type HomeTaskWork =
  | { kind: "steps"; title: string; steps: HomeTaskStep[]; note?: string }
  | { kind: "preview"; sections: HomeTaskPreviewSection[]; note?: string };

export interface HomeTaskChoice {
  id: string;
  label: string;
}

export interface HomeTaskFile {
  id: string;
  name: string;
  meta?: string;
}

/** A finished task's result, and the one next step its Expert offers. */
export interface HomeTaskResult {
  summary: string;
  files: HomeTaskFile[];
  nextStep: { ask: string; button: string } | null;
}

export interface HomeTaskCardView {
  id: string;
  kind: HomeTaskCardKind;
  /** Short label for the card stepper: "10 emails", "Refund". */
  label: string;
  expert: HomeTaskExpertView;
  /** The ask, in the Expert's own words. A result card's title. */
  ask: string;
  whyNow?: string | null;
  /** How many other waiting items this card holds up. */
  holds?: number;
  facts?: HomeTaskFact[];
  actions?: HomeTaskAction[];
  approvals?: HomeTaskApprovalGroup | null;
  choices?: HomeTaskChoice[];
  work?: HomeTaskWork | null;
  result?: HomeTaskResult | null;
  skipped?: boolean;
  /** Set once the card is answered, here or elsewhere ("Answered elsewhere"). */
  answered?: string | null;
}

export type HomeTeamMemberState =
  | "needs_you"
  | "working"
  | "new_result"
  | "scheduled"
  | "ready";

export interface HomeTeamMemberView {
  expert: HomeTaskExpertView;
  state: HomeTeamMemberState;
  /** Things that need you, for `needs_you`. */
  count?: number;
  /** What a working member is doing: "Found 9 of 15". */
  line?: string;
  /** Next run of a scheduled member: "tomorrow 9:00 AM". */
  nextRun?: string;
}

export interface HomeScheduledTaskView {
  id: string;
  expert: HomeTaskExpertView;
  title: string;
  line: string;
  /** "Tomorrow 8 AM". */
  when?: string;
}

export interface HomeFinishedTaskView {
  id: string;
  expert: HomeTaskExpertView;
  title: string;
  line: string;
  /** "Yesterday", "Mon". */
  when: string;
}

export interface HomeTaskIdeaView {
  id: string;
  expert: HomeTaskExpertView;
  ask: string;
  why: string;
}

export interface HomeTaskStarterView {
  id: string;
  expert: HomeTaskExpertView;
  title: string;
  ask: string;
  why: string;
  eta?: string;
  steps: string[];
  note?: string;
}

export interface HomeTaskStarters {
  intro: string;
  starters: HomeTaskStarterView[];
}

export interface HomeTasksView {
  cards: HomeTaskCardView[];
  team: HomeTeamMemberView[];
  idea: HomeTaskIdeaView | null;
  finishedThisWeek: number;
  finished: HomeFinishedTaskView[];
  scheduled: HomeScheduledTaskView[];
  /** First visit: one starter task, the rest as a list. */
  starter: HomeTaskStarters | null;
}

export interface HomeTasksCallbacks {
  onAnswerApprovals: (
    cardId: string,
    approvedIds: string[],
    declinedIds: string[],
  ) => void;
  onAnswerQuestion?: (cardId: string, choiceId: string) => void;
  onCardAction?: (cardId: string, actionId: string) => void;
  onNextStep?: (cardId: string, accept: boolean) => void;
  onOpenFile?: (cardId: string, fileId: string) => void;
  onSkip: (cardId: string) => void;
  onOpenInChat: (card: HomeTaskCardView) => void;
  onStartIdea: (idea: HomeTaskIdeaView) => void;
  onAnotherIdea: () => void;
  onOpenExpert?: (expertId: string | null) => void;
  onMessageExpert?: (expertId: string | null) => void;
  onOpenFinished?: () => void;
  onOpenFinishedTask?: (task: HomeFinishedTaskView) => void;
  onAcceptStarter: (starter: HomeTaskStarterView) => void;
}

/** What a card can do, bound by HomeTasks to the callbacks and its own
 *  answered and skipped state. */
export interface HomeTaskCardHandlers {
  answerApprovals: (
    card: HomeTaskCardView,
    approvedIds: string[],
    declinedIds: string[],
    confirmation: string,
  ) => void;
  answerQuestion: (card: HomeTaskCardView, choice: HomeTaskChoice) => void;
  runAction: (card: HomeTaskCardView, actionId: string) => void;
  answerNextStep: (card: HomeTaskCardView, accept: boolean) => void;
  openFile: (card: HomeTaskCardView, fileId: string) => void;
  openInChat: (card: HomeTaskCardView) => void;
  skip: (card: HomeTaskCardView) => void;
}
