import type { HomeFeed } from "@/app/api/__generated__/models/homeFeed";
import type { HomeIdea } from "@/app/api/__generated__/models/homeIdea";
import type { HomeTaskCard } from "@/app/api/__generated__/models/homeTaskCard";
import type { SuggestedTask } from "@/app/api/__generated__/models/suggestedTask";
import type { TaskView } from "@/app/api/__generated__/models/taskView";
import type { TeamMemberState } from "@/app/api/__generated__/models/teamMemberState";
import { getChatHref } from "@/app/(platform)/copilot/components/SuggestedTasks/helpers";
import { ANSWERED_ELSEWHERE, expertKey } from "../HomeTasks/helpers";
import type {
  HomeTaskCardView,
  HomeTasksView,
  HomeTeamMemberView,
} from "../HomeTasks/types";
import { toCardView } from "./cardHelpers";
import { withDistinctLabels } from "./chipLabels";
import { toExpertView } from "./expertHelpers";
import { toReceiptView } from "./receiptHelpers";
import {
  toFinishedView,
  toIdeaView,
  toMotionView,
  toScheduledView,
  toStarterView,
} from "./rowHelpers";
import {
  finishedThisWeek,
  finishedToday,
  runText,
  toDate,
} from "./timeHelpers";
import type { FeedCard } from "./useStickyCards";

/** How often Home reads the feed: every minute, every 15 seconds while
 *  someone works, so a finished result shows soon after it lands, and
 *  every 5 seconds while a task carries an answer its Expert has not
 *  replied to yet, so the reply shows as soon as it lands. */
export const REFRESH_MS = 60_000;
export const WORKING_REFRESH_MS = 15_000;
export const ANSWERED_REFRESH_MS = 5_000;

export function feedRefreshMs(feed: HomeFeed | null | undefined) {
  if ((feed?.summary?.carrying_on ?? 0) > 0) return ANSWERED_REFRESH_MS;
  return (feed?.summary?.working ?? 0) > 0 ? WORKING_REFRESH_MS : REFRESH_MS;
}

interface ViewOptions {
  /** When the feed was read: every "since" and "next" is said against it. */
  now: Date;
  cards: FeedCard[];
  /** Cards the person skipped on this page, by their id there. */
  skippedHere: string[];
  /** Results seen on this page, by their id there. */
  seenHere: string[];
  ideaIndex: number;
  startingId: string | null;
  canStart: boolean;
}

/** The feed as Home's cards draw it. No API type goes past this file. */
export function toHomeTasksView(
  feed: HomeFeed,
  {
    now,
    cards,
    skippedHere,
    seenHere,
    ideaIndex,
    startingId,
    canStart,
  }: ViewOptions,
): HomeTasksView {
  const ideas = feedIdeas(feed).map(toIdeaView);
  const firstVisit = isFirstVisit(feed) && ideas.length > 0;
  const skippedSibling = skippedSiblings(cards, skippedHere);
  const shown = cards.filter(({ card }) => isShownToday(card, now, seenHere));
  const views = withDistinctLabels(
    shown.map(({ card, answeredElsewhere }) => ({
      ...toCardView(card, now),
      id: viewIdOf(card),
      skipped: Boolean(card.skipped) && !skippedSibling.has(viewIdOf(card)),
      answered: answeredElsewhere ? ANSWERED_ELSEWHERE : null,
    })),
  );
  return {
    cards: views,
    team: withCardOwners(
      (feed.team ?? []).map((member) => toTeamView(member, now)),
      views,
    ),
    inMotion: (feed.in_motion ?? []).map(toMotionView),
    // No idea while someone works: In motion shows the work, and ideas
    // come back once the work is done.
    idea:
      firstVisit || !ideas.length || (feed.summary?.working ?? 0) > 0
        ? null
        : ideas[ideaIndex % ideas.length],
    hasAnotherIdea: ideas.length > 1,
    finishedThisWeek: feed.finished_this_week ?? 0,
    // The feed sends the newest finished of any age; the lists under
    // "Finished this week" hold only this week's, as their count does.
    finished: (feed.finished ?? [])
      .filter((task) => finishedThisWeek(task.finished_at, now))
      .map((task) => toFinishedView(task, now)),
    scheduled: (feed.scheduled ?? []).map((task) => toScheduledView(task, now)),
    starter: firstVisit
      ? {
          intro: `${ideaCount(ideas.length)} from what you told Otto. Pick one to start.`,
          starters: feedIdeas(feed).map(toStarterView),
        }
      : null,
    attentionCount: feed.attention?.length ?? 0,
    readAt: now.getTime(),
    startingId,
    canStart,
    receipt: feed.receipt ? toReceiptView(feed.receipt, now) : null,
  };
}

/** The server skips a whole task, so every card of a skipped task comes
 *  back marked skipped. One skipped here marks only itself: its siblings
 *  that were not skipped here keep their place. */
function skippedSiblings(cards: FeedCard[], skippedHere: string[]) {
  const skipped = new Set(skippedHere);
  const tasks = new Set(
    cards
      .filter(({ card }) => skipped.has(viewIdOf(card)))
      .map(({ card }) => card.task.id),
  );
  return new Set(
    cards
      .map(({ card }) => card)
      .filter((card) => tasks.has(card.task.id))
      .map(viewIdOf)
      .filter((id) => !skipped.has(id)),
  );
}

/** The task's chat, opened at the task's card (the chat reads
 *  `#task-<id>`, as its own task links do). */
export function taskChatHref(task: Pick<TaskView, "id" | "session_id">) {
  return `${getChatHref(task.session_id)}#task-${task.id}`;
}

/** A result already seen stays for the calendar day it finished in (the
 *  server sends those of the last day), and one seen on this page stays
 *  until the person moves on; every other card shows. */
function isShownToday(card: HomeTaskCard, now: Date, seenHere: string[]) {
  if (card.kind !== "result" || !card.task.seen) return true;
  if (seenHere.includes(viewIdOf(card))) return true;
  return finishedToday(card.task.finished_at ?? card.created_at, now);
}

/** A card's id on the page. An ask that comes back later (a new question,
 *  a second stop) is a new card, never one already answered here. */
export function viewIdOf(card: HomeTaskCard) {
  if (card.kind === "approvals" || card.kind === "result") return card.id;
  return `${card.id}@${toDate(card.created_at)?.getTime() ?? 0}`;
}

export function feedIdeas(feed: HomeFeed): HomeIdea[] {
  return [...(feed.idea ? [feed.idea] : []), ...(feed.other_ideas ?? [])];
}

/** Nothing has happened yet: no task anywhere, only ideas to start. */
function isFirstVisit(feed: HomeFeed) {
  return (
    !feed.cards?.length &&
    !feed.attention?.length &&
    !feed.finished_this_week &&
    !feed.finished?.length &&
    !feed.scheduled?.length &&
    !feed.summary.working
  );
}

const COUNT_WORDS = ["", "One idea", "Two ideas", "Three ideas", "Four ideas"];

function ideaCount(count: number) {
  return COUNT_WORDS[count] ?? `${count} ideas`;
}

/** The suggested task an idea starts, as the suggestions list sends it. */
export function ideaAsTask(idea: HomeIdea): SuggestedTask {
  return {
    id: idea.suggested_task_id,
    title: idea.title,
    prompt: idea.prompt,
    icon: idea.icon,
    why: idea.why ?? null,
    expert_id: idea.expert?.id ?? null,
    expert_name: idea.expert?.name ?? null,
    expert_template_id: idea.expert_template_id ?? null,
    state: "open",
  };
}

function toTeamView(member: TeamMemberState, now: Date): HomeTeamMemberView {
  const working = member.working ?? 0;
  return {
    expert: toExpertView(member.expert),
    state: member.state,
    count:
      member.state === "needs_you"
        ? member.needs_you
        : member.state === "new_result"
          ? member.new_results
          : undefined,
    // What they are doing; else how much, when it is more than one task.
    line:
      member.line || (working > 1 ? `Working on ${working} tasks` : undefined),
    nextRun: runText(member.next_run_at, now),
    counts: { working, scheduled: member.scheduled ?? 0 },
    working: (member.working_tasks ?? []).map((task) => ({
      id: task.id,
      title: task.title,
      line: task.line ?? null,
      sessionId: task.session_id,
    })),
  };
}

/** A card kept on screen after the feed let it go (a result already seen)
 *  still has its Expert in the row, so the row and the cards agree. */
function withCardOwners(
  team: HomeTeamMemberView[],
  cards: HomeTaskCardView[],
): HomeTeamMemberView[] {
  const known = new Set(team.map((member) => expertKey(member.expert)));
  const missing = cards
    .filter((card) => !card.answered && !known.has(expertKey(card.expert)))
    .map((card) => card.expert)
    .filter(
      (expert, index, all) =>
        all.findIndex((other) => expertKey(other) === expertKey(expert)) ===
        index,
    );
  return [
    ...team,
    ...missing.map((expert) => ({
      expert,
      state: "ready" as const,
      counts: { working: 0, scheduled: 0 },
    })),
  ];
}

export function cardsById(cards: FeedCard[]) {
  return new Map(cards.map(({ card }) => [viewIdOf(card), card]));
}
