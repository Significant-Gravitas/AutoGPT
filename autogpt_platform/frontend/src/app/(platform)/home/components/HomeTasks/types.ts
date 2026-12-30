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
  /** What the row opens to; a part with nothing more to show has none, and
   *  its row does not open. */
  preview?: HomeTaskPreviewSection;
}

/** Approvals of the same kind in one task and park turn. The verb makes the
 *  button say what will happen: "Send all 10", "Publish 2 of 3". */
export interface HomeTaskApprovalGroup {
  verb: string;
  pastVerb: string;
  noun: { one: string; many: string };
  parts: HomeTaskApprovalPart[];
  /** The list's name for screen readers: "10 emails to send". */
  listTitle: string;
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
  /** What the card leads with: what was found, else the Expert's result
   *  line, else "I finished …" (the server's `result_lead`). */
  lead: string;
  /** Up to three short points on what was found; none when the Expert
   *  gave none. */
  points: string[];
  /** What the answered actions came to: "8 sent, 2 not sent"; empty when
   *  none were counted. */
  countLine: string;
  /** The line under the result in a teammate's sheet: the count line, else
   *  how many files were saved. */
  summary: string;
  files: HomeTaskFile[];
  nextStep: { ask: string; button: string } | null;
  /** Already looked at: it stays for the day, after the new ones, without
   *  New, and counts as new nowhere. */
  seen?: boolean;
}

export interface HomeTaskCardView {
  id: string;
  kind: HomeTaskCardKind;
  /** The task the card is from, and the chat it lives in, when known. */
  taskId?: string;
  sessionId?: string;
  /** The organization and team that chat is in, which opening it switches
   *  to; absent when not known. */
  organizationId?: string | null;
  teamId?: string | null;
  /** Short label for the card stepper: "10 emails", "Refund". */
  label: string;
  /** The task the card is for, named in full where the label is short. */
  title?: string;
  expert: HomeTaskExpertView;
  /** The ask, in the Expert's own words. A result card's title. */
  ask: string;
  whyNow?: string | null;
  /** How many other waiting items this card holds up. */
  holds?: number;
  facts?: HomeTaskFact[];
  /** One line under the why-now line: why it asks, or that it can't be
   *  undone. */
  note?: string | null;
  /** What the answers came to so far, as the result line says it: "9 sent,
   *  1 failed". */
  progress?: string | null;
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
  /** Next run of a scheduled member, as the row says it: "Fri, 8:00 AM",
   *  "Today, 8:00 AM". */
  nextRun?: string;
  /** Everything the member has, when known: the row then counts needs and
   *  results from the cards still open here, so it moves with each answer. */
  counts?: { working: number; scheduled: number };
  /** The tasks they work on now, newest first, when known. */
  working?: HomeWorkingTaskView[];
}

/** A task a teammate works on now: its title and what it is doing. */
export interface HomeWorkingTaskView {
  id: string;
  title: string;
  line: string | null;
  /** The chat it lives in, when known, so its row opens it, and that chat's
   *  organization and team. */
  sessionId?: string;
  organizationId?: string | null;
  teamId?: string | null;
}

export interface HomeScheduledTaskView {
  id: string;
  expert: HomeTaskExpertView;
  title: string;
  line: string;
  /** When it runs next, as a sheet's row ends: "Fri, 8:00 AM". */
  when?: string;
  /** "Fri, 8:00 AM", "Today, 8:00 AM", as Every week ends its row; none
   *  when not known. */
  nextRun?: string;
  /** Calendar weeks in a row with a delivered run, from recorded runs
   *  only; 0 or absent when none are counted. */
  weeksInARow?: number;
}

/** A task being worked on now, as In motion lists it. */
export interface HomeMotionTaskView {
  id: string;
  expert: HomeTaskExpertView;
  title: string;
  /** What the Expert is doing, in one plain line. */
  line: string;
  /** Its steps, when it has any: none means no meter. */
  progress: { done: number; total: number } | null;
  /** The chat it lives in, so its row opens it at the task's card, and
   *  that chat's organization and team. */
  sessionId?: string;
  organizationId?: string | null;
  teamId?: string | null;
}

export interface HomeFinishedTaskView {
  id: string;
  expert: HomeTaskExpertView;
  title: string;
  line: string;
  /** "Yesterday", "Mon". */
  when: string;
}

/** One thing the customer will get from an idea: "Who churned", then what
 *  it is. Never a number or a sample value. */
export interface HomeTaskIdeaGetView {
  label: string;
  detail: string;
}

export interface HomeTaskIdeaView {
  id: string;
  expert: HomeTaskExpertView;
  ask: string;
  why: string;
  /** What the customer will get; empty when the idea has none stored. */
  gets?: HomeTaskIdeaGetView[];
}

export interface HomeTaskStarterView {
  id: string;
  expert: HomeTaskExpertView;
  title: string;
  ask: string;
  why: string;
  /** What the customer will get, from the plan; empty when the idea has
   *  none stored, and then the card has no right side. */
  gets?: HomeTaskIdeaGetView[];
  /** One line under the ask on what happens. No stored idea carries one
   *  yet, so the feed sets none and the card leaves it out. */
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
  /** The tasks being worked on now, newest first. */
  inMotion: HomeMotionTaskView[];
  idea: HomeTaskIdeaView | null;
  finishedThisWeek: number;
  finished: HomeFinishedTaskView[];
  scheduled: HomeScheduledTaskView[];
  /** First visit: one starter task, the rest as a list. */
  starter: HomeTaskStarters | null;
  /** Rows under the card that no card asks (the old Home's rows). */
  attentionCount?: number;
  /** When the feed behind this view was read (ms since the epoch): an
   *  answer given here since then is not in it yet. */
  readAt?: number;
  /** The idea or starter on its way to a chat now. */
  startingId?: string | null;
  /** False while an idea can't be started yet. */
  canStart?: boolean;
  /** Another idea is one click away. */
  hasAnotherIdea?: boolean;
  /** In a trial's last day, Home leads with it. */
  receipt?: HomeTrialReceiptView | null;
}
