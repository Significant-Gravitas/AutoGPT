import { http, HttpResponse, type JsonBodyType } from "msw";
import { getGetHomeFeedMockHandler200 } from "@/app/api/__generated__/endpoints/tasks/tasks.msw";
import type { ApprovalPart } from "@/app/api/__generated__/models/approvalPart";
import type { HomeFeed } from "@/app/api/__generated__/models/homeFeed";
import type { HomeIdea } from "@/app/api/__generated__/models/homeIdea";
import type { HomeTaskCard } from "@/app/api/__generated__/models/homeTaskCard";
import type { TaskExpert } from "@/app/api/__generated__/models/taskExpert";
import type { TaskView } from "@/app/api/__generated__/models/taskView";
import type { TeamMemberState } from "@/app/api/__generated__/models/teamMemberState";
import { heldReview } from "@/app/(platform)/copilot/components/ApprovalQueue/__tests__/fixtures";
import { server } from "@/mocks/mock-server";

// Home feeds as GET /api/tasks/home sends them, for the tasks Home's tests.
// Times are fixed against a pinned clock: a Friday afternoon.
export const NOW = new Date("2026-12-04T15:00:00Z");

export function hoursAgo(hours: number) {
  return new Date(NOW.getTime() - hours * 3_600_000);
}

export const max: TaskExpert = {
  id: "expert-max",
  name: "Max",
  role: "Sales",
  avatar_url: null,
};
export const frankie: TaskExpert = {
  id: "expert-frankie",
  name: "Frankie",
  role: "Ops",
  avatar_url: null,
};
export const remy: TaskExpert = {
  id: "expert-remy",
  name: "Remy",
  role: "Email & Lifecycle",
  avatar_url: null,
};

export function taskView(
  id: string,
  overrides: Partial<TaskView> = {},
): TaskView {
  return {
    id,
    title: "Quote follow-ups",
    status: "NEEDS_YOU",
    live_status: "NEEDS_YOU",
    origin: "TODO_LIST",
    expert: max,
    session_id: `chat-${id}`,
    steps: [],
    steps_done: 0,
    steps_total: 0,
    approvals: [],
    skipped: false,
    seen: false,
    created_at: hoursAgo(30),
    updated_at: hoursAgo(1),
    ...overrides,
  };
}

/** One email Max wants to send, held by the gate as a Gmail block call. */
export function emailPart(
  id: string,
  to: string,
  subject = "Your framing quote",
): ApprovalPart {
  const review = heldReview({
    id,
    tool: "run_capability",
    mode: "auto",
    subject: {
      kind: "block",
      key: "block:b-gmail",
      name: "Gmail Send",
      effect: "external",
      irreversible: true,
      block_id: "b-gmail",
    },
    args: {
      to: [to],
      subject,
      body: `Hi, checking in on the quote I sent on Monday.\n\nThe price holds until Friday.`,
    },
  });
  return {
    review_id: review.node_exec_id,
    tool_call_id: `call-${id}`,
    tool: "run_capability",
    headline: "Run “Gmail Send”",
    review,
    created_at: hoursAgo(26),
  };
}

export function approvalsCard(
  task: TaskView,
  parts: ApprovalPart[],
  overrides: Partial<HomeTaskCard> = {},
): HomeTaskCard {
  return {
    id: `approvals-${task.id}-g1`,
    kind: "approvals",
    task,
    expert: task.expert,
    ask:
      parts.length === 1
        ? "OK to send this email?"
        : `OK to send these ${parts.length} emails?`,
    why_now: "Nothing runs until you say so.",
    created_at: hoursAgo(26),
    skipped: false,
    holds: 0,
    approvals: parts,
    ...overrides,
  };
}

export function askCard(
  kind: "question" | "setup" | "stuck" | "result",
  task: TaskView,
  ask: string,
  overrides: Partial<HomeTaskCard> = {},
): HomeTaskCard {
  return {
    id: `${kind}-${task.id}`,
    kind,
    task,
    expert: task.expert,
    ask,
    why_now: "",
    created_at: hoursAgo(2),
    skipped: false,
    holds: 0,
    approvals: [],
    ...overrides,
  };
}

export function member(
  expert: TaskExpert | null,
  state: TeamMemberState["state"],
  counts: Partial<TeamMemberState> = {},
): TeamMemberState {
  return { expert, state, ...counts };
}

export function idea(id: string, title: string, expert: TaskExpert | null) {
  return {
    suggested_task_id: id,
    title,
    prompt: `Please ${title.toLowerCase()}.`,
    ask: `Want me to ${title.charAt(0).toLowerCase()}${title.slice(1)}?`,
    why: "You told Otto you want more studio customers",
    icon: "sparkle",
    expert,
    expert_template_id: null,
  } satisfies HomeIdea;
}

/** A feed with the team row counted from its cards, as the server counts. */
export function homeFeed(overrides: Partial<HomeFeed> = {}): HomeFeed {
  const cards = overrides.cards ?? [];
  return {
    cards,
    attention: [],
    team: [member(null, "ready")],
    summary: {
      needs_you: cards.filter((card) => card.kind !== "result").length,
      new_results: cards.filter((card) => card.kind === "result").length,
      working: 0,
    },
    idea: null,
    other_ideas: [],
    finished_this_week: 0,
    finished: [],
    scheduled: [],
    receipt: null,
    ...overrides,
  };
}

/** Serves the feeds in turn, the last one from then on. */
export function serveFeeds(...feeds: HomeFeed[]) {
  const requests: Request[] = [];
  server.use(
    getGetHomeFeedMockHandler200(({ request }) => {
      requests.push(request);
      return feeds[Math.min(requests.length - 1, feeds.length - 1)];
    }),
  );
  return requests;
}

/** Captures what Home posts to a URL, answering with `status` and `body`. */
export function capturePosts(
  path: RegExp,
  status = 200,
  body: JsonBodyType = {},
) {
  const bodies: unknown[] = [];
  const urls: string[] = [];
  server.use(
    http.post(path, async ({ request }) => {
      urls.push(request.url);
      const text = await request.text();
      bodies.push(text ? JSON.parse(text) : null);
      return HttpResponse.json(body, { status });
    }),
  );
  return { bodies, urls };
}
