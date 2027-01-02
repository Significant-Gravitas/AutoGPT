import {
  Alert01Icon,
  Calendar03Icon,
  Calendar04Icon,
  Clock01Icon,
  PlayIcon,
  Time04Icon,
  WorkflowSquare01Icon,
} from "@hugeicons/core-free-icons";
import { Expert } from "@/app/api/__generated__/models/expert";
import { getExpertTopicHex } from "@/components/molecules/ExpertAvatar/colors";
import { ExpertPod } from "@/app/api/__generated__/models/expertPod";
import { ExpertWorkflowRef } from "@/app/api/__generated__/models/expertWorkflowRef";
import { GraphExecutionJobInfo } from "@/app/api/__generated__/models/graphExecutionJobInfo";
import { CopilotSkillInfo } from "@/app/api/__generated__/models/copilotSkillInfo";
import { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { creditsToUsdLabel } from "@/lib/credits";

/** Section headings sit outside the cards, so they need the cards' own content
 *  inset (1px border-box padding + p-4, matching AutopilotCard's p-5) to line
 *  up with the text inside them instead of with the card edge. */
export const SECTION_INSET_CLASS = "px-4";

/** The Button atom's `xs` size for components that style a raw trigger instead
 *  of taking Button props (schedule rows, the edit-schedule modal trigger). */
export const ACTION_BUTTON_CLASS =
  "h-7 min-w-0 !rounded-md px-2.5 text-caption";

interface PodGroup {
  pod: ExpertPod;
  experts: Expert[];
}

export const AUTOPILOT_ROLE = "Head of AI";

export function getExpertCover(
  expert: Pick<Expert, "id" | "avatar_url" | "color" | "role" | "categories">,
) {
  return {
    art: null,
    color: getExpertTopicHex({
      avatarUrl: expert.avatar_url,
      categories: expert.categories,
      role: expert.role,
    }),
  };
}

export const AUTOPILOT_PILL_CLASS =
  "border border-border-base bg-surface-muted text-foreground-body";

/** Otto owns whatever no hired expert does: every library workflow that
 *  is not installed on an expert, shaped like an expert workflow so the expert
 *  page's cards can render it. A schedule on the same graph gives it its cron. */
export function getAutopilotWorkflows(
  experts: Expert[],
  libraryAgents: LibraryAgent[],
  schedules: GraphExecutionJobInfo[],
): ExpertWorkflowRef[] {
  const owned = new Set(
    experts.flatMap((expert) =>
      expert.workflows.flatMap((workflow) =>
        [workflow.library_agent_id, workflow.graph_id].filter(Boolean),
      ),
    ),
  );
  return libraryAgents
    .filter((agent) => !owned.has(agent.id) && !owned.has(agent.graph_id))
    .map((agent) => {
      const schedule = schedules.find(
        (item) => item.graph_id === agent.graph_id,
      );
      return {
        id: agent.id,
        store_listing_version_id: null,
        library_agent_id: agent.id,
        graph_id: agent.graph_id,
        name: agent.name,
        description: agent.description || null,
        schedule_cron:
          schedule?.cron ?? agent.recommended_schedule_cron ?? null,
        schedule_id: schedule?.id ?? null,
      };
    });
}

/** Library skills no hired expert has claimed; Otto falls back to these. */
export function getAutopilotSkills(
  experts: Expert[],
  librarySkills: CopilotSkillInfo[],
) {
  const claimed = new Set(
    experts.flatMap((expert) =>
      expert.skills.map((name) => name.toLowerCase()),
    ),
  );
  return librarySkills
    .filter((skill) => !claimed.has(skill.name.toLowerCase()))
    .sort((a, b) => a.name.localeCompare(b.name));
}

/** Sized by the available width, not the viewport, so the roster reflows
 *  when a side panel takes space. */
export const TEAM_GRID_CLASS =
  "grid grid-cols-[repeat(auto-fill,minmax(300px,1fr))] gap-4";

/** Mirrors `CreatePodRequest.name`'s `max_length` on the backend. */
export const POD_NAME_MAX_LENGTH = 100;

interface AssignToastArgs {
  podId: string | null;
  destinationName?: string;
}

/** `destinationName` is absent when the target pod is missing from the locally
 *  cached pod list, which the caller repairs by refetching pods. */
export function getAssignToastTitle({
  podId,
  destinationName,
}: AssignToastArgs) {
  if (podId === null) return "Removed from pod";
  return destinationName ? `Moved to ${destinationName}` : "Expert moved";
}

/** Split hired experts into their named pods (creation order, all pods kept
 *  so a just-created empty pod still shows) plus the ungrouped remainder. An
 *  expert whose `pod_id` points at a missing pod falls back to ungrouped. */
export function groupExpertsByPods(
  experts: Expert[],
  pods: ExpertPod[],
): { groups: PodGroup[]; ungrouped: Expert[] } {
  const membersByPod = new Map<string, Expert[]>(
    pods.map((pod) => [pod.id, []]),
  );
  const ungrouped: Expert[] = [];
  for (const expert of experts) {
    const members = expert.pod_id ? membersByPod.get(expert.pod_id) : undefined;
    if (members) members.push(expert);
    else ungrouped.push(expert);
  }
  return {
    groups: pods.map((pod) => ({
      pod,
      experts: membersByPod.get(pod.id) ?? [],
    })),
    ungrouped,
  };
}

export function getLastRun(expert: Expert) {
  if (!expert.last_run_at) return null;
  const at = expert.last_run_at;
  if (expert.last_run_status === "COMPLETED")
    return { label: "Last run succeeded", at };
  if (expert.last_run_status === "FAILED")
    return { label: "Last run failed", at };
  return { label: "Last run", at };
}

export function getWeeklySpend(expert: Expert) {
  if (expert.weekly_budget == null || expert.weekly_budget <= 0) return null;
  return { spent: expert.weekly_spend ?? 0, budget: expert.weekly_budget };
}

/** What the card says about this week's spend. With a budget it is "spent /
 *  budget"; without one the spend still shows ("$2 this week, no cap") so a
 *  missing or switched-off limit never hides what an expert costs. */
export function getWeeklySpendLabel(expert: Expert) {
  const budgeted = getWeeklySpend(expert);
  if (budgeted) {
    return `${creditsToUsdLabel(budgeted.spent)} / ${creditsToUsdLabel(budgeted.budget)}`;
  }
  const spent = expert.weekly_spend ?? 0;
  if (spent > 0) return `${creditsToUsdLabel(spent)} this week, no cap`;
  return "No budget";
}

/** Spend-only copy for the budget dialog, which already prefixes "This week:". */
export function getThisWeekSpendLabel(expert: Expert) {
  const budgeted = getWeeklySpend(expert);
  if (budgeted) {
    return `${creditsToUsdLabel(budgeted.spent)} / ${creditsToUsdLabel(budgeted.budget)}`;
  }
  return `${creditsToUsdLabel(expert.weekly_spend ?? 0)} spent, no cap`;
}

export type ShortSpendWindow = "day" | "fivehour";

/** Each window an owner can restart the count of with its Reset button. */
export type SpendWindow = "week" | ShortSpendWindow;

// The optional daily and 5-hour caps. Null when the cap is not set (the
// backend treats a null or 0 cap as no limit).
export function getShortWindowSpend(expert: Expert, window: ShortSpendWindow) {
  const isDay = window === "day";
  const budget = isDay ? expert.daily_budget : expert.five_hour_budget;
  if (budget == null || budget <= 0) return null;
  return {
    spent: (isDay ? expert.daily_spend : expert.five_hour_spend) ?? 0,
    budget,
    resetsAt:
      (isDay ? expert.daily_resets_at : expert.five_hour_resets_at) ?? null,
  };
}

/** A window's reset time as the owner's clock shows it. The generated client
 *  types the timestamp as `Date`, but the JSON body keeps it as an ISO string;
 *  `new Date()` accepts either. Null once the time has passed: the page is
 *  then showing a window that rolled over since it loaded, and says nothing
 *  rather than something stale. */
export function formatResetTime(
  resetsAt: Date | string | null | undefined,
  now = Date.now(),
) {
  if (!resetsAt) return null;
  const at = new Date(resetsAt).getTime();
  if (Number.isNaN(at) || at <= now) return null;
  return new Date(at).toLocaleTimeString([], {
    hour: "numeric",
    minute: "2-digit",
  });
}

/** The same in a sentence: "at 6:00 PM", or "tomorrow at 1:00 AM". For one that is
 *  never more than a day ahead. */
export function describeResetTime(at: Date | string, now: Date) {
  const time = formatResetTime(at, now.getTime());
  if (!time) return null;
  const isToday = new Date(at).toDateString() === now.toDateString();
  return isToday ? `at ${time}` : `tomorrow at ${time}`;
}

// Read the expert again this long after a window rolls over, so the server's
// clock has passed the reset too.
const LIMIT_RESET_REFETCH_DELAY_MS = 1_000;
// The longest the page waits to read again while it still shows a window
// that has ended.
const LIMIT_RESET_RETRY_MAX_MS = 60_000;

/** How long until the page should read the expert again for a daily or
 *  5-hour limit it has set, so the meter starts the new window without a
 *  reload. False when no such limit is set. */
export function msUntilLimitReset(
  expert: Expert | null | undefined,
  now = Date.now(),
) {
  if (!expert) return false;
  return msUntilSoonestReset(
    (["day", "fivehour"] as const).map(
      (window) => getShortWindowSpend(expert, window)?.resetsAt,
    ),
    now,
  );
}

/** Just after the soonest of these resets. A window already over when its read
 *  arrived (taken just before the reset, or by a server whose clock is behind
 *  the browser's) is read again after as long as it has been over, from a
 *  second up to a minute. False without any. */
export function msUntilSoonestReset(
  resets: (Date | string | null | undefined)[],
  now = Date.now(),
) {
  const waits = resets.flatMap((resetsAt) => {
    if (!resetsAt) return [];
    const wait = new Date(resetsAt).getTime() - now;
    if (Number.isNaN(wait)) return [];
    if (wait > 0) return [wait + LIMIT_RESET_REFETCH_DELAY_MS];
    return [
      Math.min(
        Math.max(-wait, LIMIT_RESET_REFETCH_DELAY_MS),
        LIMIT_RESET_RETRY_MAX_MS,
      ),
    ];
  });
  if (waits.length === 0) return false;
  return Math.min(...waits);
}

export type ExpertRosterStatus = "idle" | "working" | "needs-you";

// Missing setup is not a card status: the Setup needed card above the
// roster names it and offers the fix.
export function getExpertRosterStatus(expert: Expert): ExpertRosterStatus {
  const runStatus = expert.last_run_status?.toUpperCase();

  if (runStatus === "RUNNING" || runStatus === "QUEUED") return "working";
  if (
    expert.schedules_paused_at ||
    runStatus === "FAILED" ||
    runStatus === "TERMINATED" ||
    runStatus === "REVIEW"
  ) {
    return "needs-you";
  }
  return "idle";
}

export function getWorkflowSchedules(
  workflow: ExpertWorkflowRef,
  schedules: GraphExecutionJobInfo[],
  graphWorkflowCounts: ReadonlyMap<ExpertWorkflowRef["graph_id"], number>,
) {
  const sameGraphWorkflowCount =
    graphWorkflowCounts.get(workflow.graph_id) ?? 0;
  return schedules.filter(
    (schedule) =>
      schedule.id === workflow.schedule_id ||
      (sameGraphWorkflowCount === 1 && schedule.graph_id === workflow.graph_id),
  );
}

export function getGraphWorkflowCounts(workflows: ExpertWorkflowRef[]) {
  const counts = new Map<ExpertWorkflowRef["graph_id"], number>();
  for (const workflow of workflows) {
    counts.set(workflow.graph_id, (counts.get(workflow.graph_id) ?? 0) + 1);
  }
  return counts;
}

export function workflowNeedsSetup(
  workflow: ExpertWorkflowRef,
  schedules?: GraphExecutionJobInfo[],
) {
  const hasSchedule = schedules
    ? schedules.length > 0
    : Boolean(workflow.schedule_id);
  return Boolean(workflow.schedule_cron) && !hasSchedule;
}

export function getNeedsSetupCount(
  expert: Expert,
  schedules?: GraphExecutionJobInfo[],
) {
  const graphWorkflowCounts = getGraphWorkflowCounts(expert.workflows);
  return expert.workflows.filter((workflow) => {
    const workflowSchedules = schedules
      ? getWorkflowSchedules(workflow, schedules, graphWorkflowCounts)
      : undefined;
    return workflowNeedsSetup(workflow, workflowSchedules);
  }).length;
}

/** Schedules belonging to an expert, soonest-firing first. Matches on the
 *  schedule's own expert_id, falling back to the workflow-ref join for
 *  schedules created before expert_id was stamped on them. */
export function getExpertSchedules(
  expert: Expert,
  schedules: GraphExecutionJobInfo[],
) {
  const workflowScheduleIds = new Set(
    expert.workflows
      .map((workflow) => workflow.schedule_id)
      .filter((id): id is string => Boolean(id)),
  );
  return schedules
    .filter(
      (schedule) =>
        schedule.expert_id === expert.id ||
        workflowScheduleIds.has(schedule.id),
    )
    .sort((a, b) => nextRunMs(a) - nextRunMs(b));
}

function nextRunMs(schedule: GraphExecutionJobInfo) {
  if (!schedule.next_run_time) return Number.POSITIVE_INFINITY;
  const t = new Date(schedule.next_run_time).valueOf();
  return Number.isNaN(t) ? Number.POSITIVE_INFINITY : t;
}

export type TeamFilter = "all" | "scheduled" | "needs-setup" | "paused";

interface FilterExpertsArgs {
  experts: Expert[];
  query: string;
  filter: TeamFilter;
  schedulesForExpert: (expert: Expert) => GraphExecutionJobInfo[];
}

/** Narrows the roster by free-text (name or role) and by the toolbar's filter.
 *  Both are applied together, so an empty result can mean either. */
export function filterExperts({
  experts,
  query,
  filter,
  schedulesForExpert,
}: FilterExpertsArgs) {
  const needle = query.trim().toLowerCase();
  return experts.filter((expert) => {
    const haystack = `${expert.name} ${expert.role}`.toLowerCase();
    if (needle && !haystack.includes(needle)) return false;
    if (filter === "scheduled") return schedulesForExpert(expert).length > 0;
    if (filter === "needs-setup")
      return getNeedsSetupCount(expert, schedulesForExpert(expert)) > 0;
    if (filter === "paused") return Boolean(expert.schedules_paused_at);
    return true;
  });
}

/** Experts on the roster: hired (not marketplace templates) and not fired. */
export function getHiredExperts(experts: Expert[]) {
  return experts.filter((expert) => !expert.is_template && !expert.is_archived);
}

/** Every skill on the team, de-duplicated and alphabetised. */
export function getTeamSkills(experts: Expert[]) {
  return Array.from(new Set(experts.flatMap((expert) => expert.skills))).sort(
    (a, b) => a.localeCompare(b),
  );
}

/** Every expert's schedules as one list, soonest-firing first. A schedule
 *  reachable from two experts (shared graph) is listed once. */
export function getTeamSchedules(
  experts: Expert[],
  schedules: GraphExecutionJobInfo[],
) {
  const byId = new Map(
    experts
      .flatMap((expert) => getExpertSchedules(expert, schedules))
      .map((schedule) => [schedule.id, schedule]),
  );
  return Array.from(byId.values()).sort((a, b) => nextRunMs(a) - nextRunMs(b));
}

interface AutopilotSummaryArgs {
  experts: Expert[];
  schedulesForExpert: (expert: Expert) => GraphExecutionJobInfo[];
}

/** Otto works across the whole team, so its card counts the team's
 *  totals. Skills are de-duplicated — two experts who can both write copy is
 *  one skill on the team, not two. */
export function getAutopilotSummary({
  experts,
  schedulesForExpert,
}: AutopilotSummaryArgs) {
  return {
    skillCount: getTeamSkills(experts).length,
    scheduleCount: new Set(
      experts.flatMap(schedulesForExpert).map((schedule) => schedule.id),
    ).size,
    workflowCount: experts.reduce(
      (total, expert) => total + expert.workflows.length,
      0,
    ),
  };
}

export const WORKFLOW_FILTERS = [
  { value: "all", label: "All workflows", icon: WorkflowSquare01Icon },
  { value: "scheduled", label: "Scheduled", icon: Calendar03Icon },
  { value: "manual", label: "Manual", icon: PlayIcon },
  { value: "needs-setup", label: "Needs setup", icon: Alert01Icon },
] as const;

export type WorkflowFilter = (typeof WORKFLOW_FILTERS)[number]["value"];

export function filterExpertWorkflows(
  workflows: ExpertWorkflowRef[],
  query: string,
  filter: WorkflowFilter,
) {
  const needle = query.trim().toLowerCase();
  return workflows.filter((workflow) => {
    if (needle) {
      const haystack =
        `${workflow.name ?? ""} ${workflow.description ?? ""}`.toLowerCase();
      if (!haystack.includes(needle)) return false;
    }
    if (filter === "all") return true;
    if (filter === "needs-setup") return workflowNeedsSetup(workflow);
    if (filter === "scheduled")
      return Boolean(workflow.schedule_cron) && !workflowNeedsSetup(workflow);
    return !workflow.schedule_cron;
  });
}

export const SCHEDULE_FILTERS = [
  { value: "all", label: "All schedules", icon: Calendar03Icon },
  { value: "today", label: "Next 24 hours", icon: Clock01Icon },
  { value: "week", label: "Next 7 days", icon: Calendar04Icon },
  { value: "later", label: "Later", icon: Time04Icon },
] as const;

export type ScheduleFilter = (typeof SCHEDULE_FILTERS)[number]["value"];

const DAY_MS = 24 * 60 * 60 * 1000;

export function filterExpertSchedules(
  schedules: GraphExecutionJobInfo[],
  query: string,
  filter: ScheduleFilter,
  now: Date = new Date(),
) {
  const needle = query.trim().toLowerCase();
  return schedules.filter((schedule) => {
    if (needle) {
      const haystack =
        `${schedule.name} ${schedule.agent_name ?? ""}`.toLowerCase();
      if (!haystack.includes(needle)) return false;
    }
    if (filter === "all") return true;
    const untilNext = nextRunMs(schedule) - now.getTime();
    if (untilNext < 0) return false;
    if (filter === "today") return untilNext <= DAY_MS;
    if (filter === "week") return untilNext <= 7 * DAY_MS;
    return untilNext > 7 * DAY_MS;
  });
}

export function isSettingUp(experts: Expert[]) {
  return experts.some((expert) => expert.setup_status === "installing");
}

/** Matches the backend's per-request cap on `GET /library/agents/batch`. */
const LIBRARY_AGENT_BATCH_SIZE = 50;

/** Sorted so filtering or re-ordering the grid reuses the cached batches. */
export function chunkLibraryAgentIDs(workflows: ExpertWorkflowRef[]) {
  const ids = [
    ...new Set(
      workflows
        .map((workflow) => workflow.library_agent_id)
        .filter((id): id is string => Boolean(id)),
    ),
  ].sort();
  const chunks: string[][] = [];
  for (let start = 0; start < ids.length; start += LIBRARY_AGENT_BATCH_SIZE) {
    chunks.push(ids.slice(start, start + LIBRARY_AGENT_BATCH_SIZE));
  }
  return chunks;
}

// The expert and Otto pages' tabs: a segmented control with a white pill
// that slides to the active tab (TabsLine's indicator, restyled). The list
// sets no z-index, so its grey track paints first, the pill (z-raised) over it
// and the labels (z-sticky) on top.
export const PROFILE_TABS_LIST_CLASS =
  "relative w-full gap-0.5 overflow-x-auto rounded-pill border-b-0 bg-surface-hover/80 p-1 [&>button]:flex-1";
export const PROFILE_TABS_INDICATOR_CLASS =
  "pointer-events-none z-raised bottom-1 top-1 h-auto rounded-pill bg-surface shadow-sm ring-1 ring-border-base/70";
export const PROFILE_TABS_TRIGGER_CLASS =
  "z-sticky rounded-pill px-3.5 py-1.5 text-body-md leading-inherit max-sm:px-2 text-foreground-tertiary transition-colors hover:text-foreground-strong data-[state=active]:text-foreground-strong [&_svg]:!size-4";
