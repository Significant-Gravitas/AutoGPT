import type { DetectedToolView } from "@/app/api/__generated__/models/detectedToolView";
import type {
  getBrainDumpPlanResponse,
  getOnboardingDetectedToolsResponse,
} from "@/app/api/__generated__/endpoints/brain-dump/brain-dump";
import type { PlanProgress } from "@/app/api/__generated__/models/planProgress";
import type { PlanResponse } from "@/app/api/__generated__/models/planResponse";
import type { RecommendedExpert } from "@/app/api/__generated__/models/recommendedExpert";
import type { SuggestedTask } from "@/app/api/__generated__/models/suggestedTask";
import type { ExpertsLabels } from "@/services/experts/experts-label";
import type { ChecklistState } from "../../../../components/ChecklistMark";

export const PLAN_POLL_MS = 1_000;
// The pipeline is done long before this on a good day. Past it the step stops
// waiting and settles: the tasks written so far (the greeting's, else the
// role plan's) become the plan, for the trial and Home too, so the cut-off is
// generous: what it costs is the plan the pipeline would have finished.
export const PLAN_MAX_WAIT_MS = 30_000;
export const PLAN_STEP_TASKS = 3;
export const MAX_TASK_TOOL_BADGES = 3;
const DETECTED_TOOLS_POLL_MS = 2_500;
// Inbox discovery still running when the plan lands is checked on for this
// long; past it the badges are left out rather than asked for indefinitely.
const DETECTED_TOOLS_MAX_WAIT_MS = 20_000;

// The labels RoleStep shows, and what to call someone in that role.
const ROLE_COPY: Record<string, { label: string; noun: string }> = {
  "Founder/CEO": { label: "Founder / CEO", noun: "founder" },
  Operations: { label: "Operations", noun: "operations lead" },
  "Sales/BD": { label: "Sales / BD", noun: "sales lead" },
  Marketing: { label: "Marketing", noun: "marketer" },
  "Product/PM": { label: "Product / PM", noun: "product manager" },
  Engineering: { label: "Engineering", noun: "engineer" },
  "HR/People": { label: "HR / People", noun: "people lead" },
};

const SHARPEN_BUSINESS =
  "Tell me about your business once you're in and I'll sharpen it.";
const SHARPEN_WORK =
  "Tell me about your work once you're in and I'll sharpen it.";

export type ConsentMoment = "trial" | "subscribe" | "continue";

const JOIN_MOMENT: Record<ConsentMoment, string> = {
  trial: "when your trial starts",
  subscribe: "when you subscribe",
  continue: "when you continue",
};

export const NOTHING_RUNS = "Nothing runs until you pick a task.";

interface RoleHeardArgs {
  role: string;
  skippedDump: boolean;
  usesTools?: boolean;
}

// What the "Based on your role" card says. Only a skipped dump is called a
// skip: a dump that failed or is still being read was not skipped.
export function roleHeard({
  role,
  skippedDump,
  usesTools = false,
}: RoleHeardArgs) {
  const copy = ROLE_COPY[role];
  if (skippedDump && usesTools) {
    if (!copy) {
      return `You skipped the questions about your work, so this plan is built from the tools you already use. ${SHARPEN_WORK}`;
    }
    return `${copy.label}. You skipped the questions about your work, so this plan is built from your role and the tools you already use. ${SHARPEN_BUSINESS}`;
  }
  const skipped = skippedDump
    ? "You skipped the questions about your work, so this"
    : "This";
  if (!copy) return `${skipped} is a first plan to get going. ${SHARPEN_WORK}`;
  const plan = `${skipped} is a first plan for ${withArticle(copy.noun)}.`;
  return `${copy.label}. ${plan} ${SHARPEN_BUSINESS}`;
}

function withArticle(noun: string) {
  return /^[aeiou]/i.test(noun) ? `an ${noun}` : `a ${noun}`;
}

export function joinNames(names: string[]) {
  if (names.length <= 1) return names.join("");
  return `${names.slice(0, -1).join(", ")} and ${names[names.length - 1]}`;
}

export function consentLine(
  names: string[],
  moment: ConsentMoment,
  joins: ExpertsLabels["joins"],
) {
  if (names.length === 0)
    return `Otto takes these on for now. You can hire experts any time. ${NOTHING_RUNS}`;
  const joinsWhat = names.length === 1 ? joins.one : joins.many;
  return `${joinNames(names)} ${joinsWhat} ${JOIN_MOMENT[moment]}. ${NOTHING_RUNS}`;
}

export function getTaskOwner(
  task: SuggestedTask,
  team: RecommendedExpert[],
): RecommendedExpert | null {
  if (!task.expert_template_id) return null;
  return (
    team.find((expert) => expert.template_id === task.expert_template_id) ??
    null
  );
}

export function getStepTasks(plan: PlanResponse) {
  return (plan.tasks ?? []).slice(0, PLAN_STEP_TASKS);
}

function escapeRegExp(value: string) {
  return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function mentionsTerm(haystack: string, term: string) {
  const clean = term.trim().toLowerCase();
  if (!clean) return false;
  return new RegExp(
    `(?<![a-z0-9])${escapeRegExp(clean)}(?![a-z0-9])`,
    "i",
  ).test(haystack);
}

export function detectedToolsPollInterval(
  response: getOnboardingDetectedToolsResponse | undefined,
  waitedMs: number,
): number | false {
  if (response && (response.status !== 200 || response.data.ready)) {
    return false;
  }
  return waitedMs < DETECTED_TOOLS_MAX_WAIT_MS ? DETECTED_TOOLS_POLL_MS : false;
}

// Only badge connectable tools that this task actually references. Never pad
// unrelated tasks with leftover inbox tools.
export function selectTaskTools(
  task: SuggestedTask,
  tools: DetectedToolView[],
): DetectedToolView[] {
  if (tools.length === 0) return [];
  const haystack = `${task.title} ${task.why ?? ""} ${task.prompt ?? ""}`;
  const matched: DetectedToolView[] = [];
  for (const tool of tools) {
    if (!tool.provider_id) continue;
    if (
      mentionsTerm(haystack, tool.display_name) ||
      mentionsTerm(haystack, tool.slug)
    ) {
      matched.push(tool);
      if (matched.length >= MAX_TASK_TOOL_BADGES) break;
    }
  }
  return matched;
}

// What the server is doing while the step waits: the tasks and the team are
// worked out side by side, then each task gets its owner.
const PROGRESS_STEPS = [
  "Turning what you told us into tasks",
  "Finding experts who fit your work",
  "Choosing who takes each task",
] as const;

const SKIPPED_TASKS_STEP = "Tailoring tasks to your role and tools";

export function getProgressSteps(
  progress: PlanProgress,
  options?: { skippedDump?: boolean },
) {
  const written = Boolean(progress.tasks_written);
  const chosen = Boolean(progress.team_chosen);
  const states: ChecklistState[] = [
    written ? "done" : "active",
    chosen ? "done" : "active",
    written && chosen ? "active" : "pending",
  ];
  return PROGRESS_STEPS.map((label, index) => ({
    label: index === 0 && options?.skippedDump ? SKIPPED_TASKS_STEP : label,
    state: states[index],
  }));
}

export const EMPTY_PLAN: PlanResponse = {
  ready: false,
  source: "fallback",
  skipped_dump: false,
  heard: null,
  team: [],
  tasks: [],
};

const SHOWN_PLAN_KEY = "autogpt:onboarding-plan:";

// Stripe sends an abandoned checkout back here; the step should come back as
// it was left, not as skeletons.
export function isCheckoutReturn(params: URLSearchParams) {
  return (
    params.get("subscription") === "cancelled" ||
    params.get("trial") === "cancelled"
  );
}

// Only a plan the server stored: one it never stored may not be what the
// trial hires, so a return asks again.
export function rememberShownPlan(userID: string | null, plan: PlanResponse) {
  if (!userID || !plan.ready) return;
  try {
    sessionStorage.setItem(`${SHOWN_PLAN_KEY}${userID}`, JSON.stringify(plan));
  } catch {
    // In-app browsers may block sessionStorage; the return then refetches.
  }
}

// A new take or a skip: the plan shown for the last take is not this one's.
export function forgetShownPlan(userID: string | null) {
  if (!userID) return;
  try {
    sessionStorage.removeItem(`${SHOWN_PLAN_KEY}${userID}`);
  } catch {
    // Nothing was stored, then.
  }
}

export function readShownPlan(userID: string | null): PlanResponse | null {
  if (!userID) return null;
  try {
    const plan = JSON.parse(
      sessionStorage.getItem(`${SHOWN_PLAN_KEY}${userID}`) ?? "null",
    );
    return plan?.ready && Array.isArray(plan.tasks) && Array.isArray(plan.team)
      ? (plan as PlanResponse)
      : null;
  } catch {
    return null;
  }
}

interface PlanAnswer {
  data?: getBrainDumpPlanResponse;
  dataUpdatedAt: number;
}

// The server's plan, if it answered at or after `since`. An answer cached
// before then, or kept through a refetch that failed, may be the take the
// user went Back from.
export function planAnsweredSince(answer: PlanAnswer, since: number) {
  const { data, dataUpdatedAt } = answer;
  return data?.status === 200 && dataUpdatedAt >= since ? data.data : null;
}

export function pause(ms: number) {
  return new Promise<void>((resolve) => setTimeout(resolve, ms));
}

// Aborts the request `send` makes when it has not answered within `ms`.
export async function withDeadline<T>(
  send: (signal: AbortSignal) => Promise<T>,
  ms: number,
) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), ms);
  try {
    return await send(controller.signal);
  } finally {
    clearTimeout(timer);
  }
}
