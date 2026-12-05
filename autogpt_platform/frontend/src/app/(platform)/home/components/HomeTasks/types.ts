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
  /** The piece as the Expert wrote it, in markdown, shown in place of
   *  `paragraphs`. */
  markdown?: string;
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
  /** One line under the facts: why it asks, or that it can't be undone. */
  note?: string | null;
  actions?: HomeTaskAction[];
  approvals?: HomeTaskApprovalGroup | null;
  choices?: HomeTaskChoice[];
  /** The right pane. A question with choices shows here what a pick decides
   *  on (what the Expert wrote when it asked), and beside the choices where
   *  there is no right pane, so no pick is made blind. */
  work?: HomeTaskWork | null;
  result?: HomeTaskResult | null;
  skipped?: boolean;
  /** Set once the card is answered, here or elsewhere ("Answered elsewhere"). */
  answered?: string | null;
}

/** What became of an answer sent from a card: it landed, the card was
 *  answered somewhere else first, or it failed and the card stays. */
export type HomeTaskAnswerOutcome =
  | { kind: "done"; text?: string }
  | { kind: "elsewhere" }
  | { kind: "failed"; message: string };

/** A callback that answers a card. Returning nothing answers it at once;
 *  returning the request keeps the card, busy, until it settles. */
export type HomeTaskAnswer = Promise<HomeTaskAnswerOutcome> | void;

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
  /** Everything the member has, when known: the row then counts needs and
   *  results from the cards still open here, so it moves with each answer. */
  counts?: { working: number; scheduled: number };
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

/** The trial-end receipt, in a trial's last day: what the trial added up
 *  to, counted by the server, and the plan that starts when it ends. */
export interface HomeTrialReceiptView {
  /** Names this trial, so "Keep my team" is remembered for it. */
  key: string;
  /** Who speaks on the card: Otto. */
  from: HomeTaskExpertView;
  /** On the person's own calendar; null when a clock change puts the end
   *  further out than tomorrow, and `endsDate` says when. */
  endsDay: "today" | "tomorrow" | null;
  /** "9:00 AM". */
  endsTime: string;
  /** "Mon, Mar 9". */
  endsDate: string;
  /** What the trial is called in a sentence: "week" for a 7-day trial. */
  period: "week" | "trial";
  /** "Pro at $19 a month", from billing. */
  plan: string;
  finished: number;
  scheduled: number;
  /** Tasks started over the trial, finished or not. */
  started: number;
  /** The team has had a task at some time, before the trial too. */
  hasHadTask: boolean;
  /** Finished over the trial as the server sent them, newest first; "Mon"
   *  as `when`. The card shows the newest few, "See all" every one. */
  finishedTasks: HomeFinishedTaskView[];
  /** On a schedule now, the first set up first; how often each runs as
   *  its line, its next run as `when`. */
  scheduledTasks: HomeScheduledTaskView[];
  /** One task to start, when nothing finished and nothing repeats. */
  starter: HomeTaskStarterView | null;
  /** Where the plan is changed and the trial cancelled. */
  billingHref: string;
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
  /** Rows under the card that no card asks (the old Home's rows). */
  attentionCount?: number;
  /** The idea or starter on its way to a chat now. */
  startingId?: string | null;
  /** False while an idea can't be started yet. */
  canStart?: boolean;
  /** Another idea is one click away. */
  hasAnotherIdea?: boolean;
  /** In a trial's last day, Home leads with it. */
  receipt?: HomeTrialReceiptView | null;
}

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
