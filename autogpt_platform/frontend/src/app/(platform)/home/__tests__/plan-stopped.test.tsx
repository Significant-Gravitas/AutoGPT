import { act } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, test } from "vitest";
import {
  RUNNING,
  servePlan,
  STOPPED,
} from "@/app/(platform)/components/PlanLine/__tests__/serve-plan";
import type { Expert } from "@/app/api/__generated__/models/expert";
import type { HomeAttentionItem } from "@/app/api/__generated__/models/homeAttentionItem";
import type { HomeTeamExpertAction } from "@/app/api/__generated__/models/homeTeamExpertAction";
import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import { getPostV2ProcessReviewActionMockHandler200 } from "@/app/api/__generated__/endpoints/executions/executions.msw";
import { getGetHomeDashboardMockHandler } from "@/app/api/__generated__/endpoints/home/home.msw";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import {
  ACME,
  OrgPlanProbe,
  PERSONAL,
} from "@/tests/integrations/org-plan-status";
import {
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import { folder } from "../../copilot/components/ApprovalQueue/__tests__/fixtures";
import { ExpertNeedsYouSection } from "../../experts/[expertId]/components/ExpertNeedsYouSection/ExpertNeedsYouSection";
import { AgentRow } from "../components/AgentTeam/components/AgentRow";
import { NeedsYou } from "../components/NeedsYou/NeedsYou";
import { UpcomingRow } from "../components/NowNext/components/UpcomingRow";
import { ada, homeHeldItem, makeDashboard } from "./heldItems";

// "Needs you" while Acme's plan has stopped. The server refuses every answer
// then, so the rows wait at the end of the list, under one line that says so.

beforeEach(() => {
  useOrgTeamStore.setState({
    activeOrgID: ACME.id,
    orgs: [PERSONAL, ACME],
    isLoaded: true,
  });
});

afterEach(() => {
  useOrgTeamStore.setState(useOrgTeamStore.getInitialState());
});

const WAITS: Record<string, string> = {
  ended: "until Acme's plan is renewed.",
  canceled: "until Acme has a plan again.",
  none: "until Acme has a plan.",
};

// A card Otto holds in a chat.
function held(id: string, name: string, organizationID = ACME.id) {
  const item = homeHeldItem(folder(id, name), { session: id });
  return {
    ...item,
    review: { ...item.review!, organization_id: organizationID },
  };
}

// A workflow's run that waits for a review.
function run(id: string): HomeAttentionItem {
  return {
    id: `approval-${id}`,
    kind: "approval",
    priority: "normal",
    title: `Step ${id}`,
    description: "Its run waits.",
    why_it_matters: "The run is paused until you decide.",
    expert: ada,
    primary_action: { label: "Review", href: `/library/runs/${id}` },
    review: {
      node_exec_id: id,
      graph_exec_id: `run-${id}`,
      user_id: "user-1",
      payload: {},
      editable: false,
      status: "WAITING",
      created_at: new Date("2026-08-09T12:00:00Z"),
      organization_id: ACME.id,
    },
  };
}

function teamExpert(
  action: HomeTeamExpertAction["action"],
  title: string,
): HomeAttentionItem {
  return {
    id: `team-${action}`,
    kind: action === "approve_more" ? "approval" : "paused",
    priority: "normal",
    title,
    description: "What is wrong.",
    why_it_matters: "What it holds up.",
    expert: ada,
    primary_action: { label: "Open team", href: "/team" },
    team_expert: {
      action,
      organization_id: ACME.id,
      team_id: "team",
      expert_id: ada.id,
    },
  };
}

const QUESTION: HomeAttentionItem = {
  id: "question-1",
  kind: "question",
  priority: "normal",
  title: "Ada has a question",
  description: "Monday or Friday?",
  why_it_matters: "The work is paused.",
  expert: ada,
  primary_action: { label: "Answer", href: "/copilot?sessionId=q" },
};

const CREDITS: HomeAttentionItem = {
  id: "credits",
  kind: "credits",
  priority: "normal",
  title: "Add credits for scheduled work",
  description: "1 scheduled workflow waits.",
  why_it_matters: "They can't run without credits.",
  primary_action: { label: "Add credits", href: "/profile/credits" },
};

// Ended by connecting a service or making a schedule, which the server refuses.
const SETUP: HomeAttentionItem = {
  id: "setup-1",
  kind: "setup",
  priority: "normal",
  title: "Finish setting up Ada",
  description: "1 service left.",
  why_it_matters: "Some work waits for it.",
  expert: ada,
  primary_action: { label: "Finish setup", href: "/team/ada" },
};

const PAUSED: HomeAttentionItem = {
  id: "paused-ada",
  kind: "paused",
  priority: "normal",
  title: "Review Ada's paused work",
  description: "Scheduled work is paused.",
  why_it_matters: "Upcoming tasks will not run.",
  expert: ada,
  primary_action: { label: "Review budget", href: "/team/ada" },
};

function show(state: OrgPlanResponse["state"], items: HomeAttentionItem[]) {
  servePlan(state);
  render(<NeedsYou dashboard={makeDashboard(items)} />);
}

function button(name: string | RegExp) {
  return screen.getByRole("button", { name });
}

function isOff(name: string | RegExp) {
  return button(name).hasAttribute("disabled");
}

// The rows' titles and the line, from the top.
function listed(...words: string[]) {
  const text = document.body.textContent ?? "";
  for (const word of words) expect(text).toContain(word);
  return [...words].sort((a, b) => text.indexOf(a) - text.indexOf(b));
}

describe("Needs you while the plan has stopped", () => {
  test.each(STOPPED)(
    "lists what waits under one line when the plan is %s, below what still works",
    async (state, reason) => {
      show(state, [
        held("a", "Alpha"),
        run("one"),
        held("own", "Own", PERSONAL.id),
        CREDITS,
        SETUP,
        PAUSED,
        QUESTION,
        teamExpert("resume", "Ada is paused"),
      ]);

      const line = `These wait ${WAITS[state]}`;
      expect(await screen.findByText(line)).toBeDefined();
      const titles = [
        "Alpha",
        "Step one",
        CREDITS.title,
        SETUP.title,
        PAUSED.title,
        QUESTION.title,
        "Ada is paused",
      ];
      expect(listed(...titles, "folder Own", line)).toEqual([
        "folder Own",
        line,
        ...titles,
      ]);

      for (const name of [
        /^Approve: .*Alpha/,
        /^Reject: .*Alpha/,
        "Approve: Step one",
        "Decline: Step one",
        "Resume: Ada is paused",
      ])
        expect(isOff(name)).toBe(true);
      const frame = button("Approve: Step one").parentElement!;
      act(() => frame.focus());
      expect((await screen.findByRole("tooltip")).textContent).toBe(reason);

      // Opening is never off, and every row counts.
      expect(screen.getByRole("link", { name: "Review" })).toBeDefined();
      for (const name of [
        "Answer",
        "Finish setup",
        "Review budget",
        "Add credits",
      ])
        expect(screen.getByRole("link", { name })).toBeDefined();
      expect(
        screen.getByRole("status", { name: "8 items need your attention" }),
      ).toBeDefined();
    },
  );

  test.each(STOPPED)("speaks of one row alone when it is %s", async (state) => {
    show(state, [held("a", "Alpha")]);
    expect(await screen.findByText(`This waits ${WAITS[state]}`)).toBeDefined();
  });

  test("switches off each thing to do about a team's expert", async () => {
    show("ended", [
      teamExpert("resume", "Ada is paused"),
      teamExpert("approve_more", "Ada needs more"),
      teamExpert("take_over", "Nobody runs the digest"),
    ]);
    await screen.findByText(`These wait ${WAITS.ended}`);
    for (const name of [
      "Resume: Ada is paused",
      "Approve more: Ada needs more",
      "Take it over: Nobody runs the digest",
    ])
      expect(isOff(name)).toBe(true);
  });

  test("counts the rows a filter leaves, and says nothing where none waits", async () => {
    show("none", [
      held("own", "Own", PERSONAL.id),
      SETUP,
      CREDITS,
      teamExpert("resume", "Ada is paused"),
    ]);
    await screen.findByText(`These wait ${WAITS.none}`);

    async function filterBy(label: string) {
      await userEvent.click(button(/^Filter interventions/));
      await userEvent.click(
        await screen.findByRole("menuitemradio", { name: label }),
      );
    }
    await filterBy("Paused");
    expect(await screen.findByText(`This waits ${WAITS.none}`)).toBeDefined();
    await filterBy("Approvals");
    await waitFor(() => expect(screen.queryByText(/ until Acme/)).toBeNull());
    expect(screen.getByText(/folder/)).toBeDefined();
  });

  test("moves the focus on in the order that is shown, past what waits", async () => {
    show("ended", [
      held("a", "Alpha", PERSONAL.id),
      held("b", "Beta"),
      held("c", "Gamma", PERSONAL.id),
    ]);
    server.use(
      getPostV2ProcessReviewActionMockHandler200({
        approved_count: 1,
        rejected_count: 0,
        failed_count: 0,
      }),
    );
    const line = await screen.findByText(`This waits ${WAITS.ended}`);
    expect(listed("Alpha", "Beta", "Gamma", line.textContent!)).toEqual([
      "Alpha",
      "Gamma",
      line.textContent,
      "Beta",
    ]);

    await userEvent.click(button(/^Approve: .*Alpha/));
    await waitFor(() =>
      expect(document.activeElement).toBe(
        button("Create library folder Gamma"),
      ),
    );
  });

  test("goes by the organization of each row, and steps through them in the list's order", async () => {
    show("canceled", [held("a", "Alpha"), held("b", "Beta", PERSONAL.id)]);
    const line = `This waits ${WAITS.canceled}`;
    await screen.findByText(line);
    expect(listed("Alpha", "Beta", line)).toEqual(["Beta", line, "Alpha"]);
    expect(isOff(/^Approve: .*Beta/)).toBe(false);

    await userEvent.click(button("Create library folder Alpha"));
    const dialog = within(await screen.findByRole("dialog"));
    expect(dialog.getByText("2 of 2")).toBeDefined();
    expect(dialog.getByText(line)).toBeDefined();
    for (const name of ["Approve", "Reject"])
      expect(
        dialog.getByRole("button", { name }).hasAttribute("disabled"),
      ).toBe(true);

    await userEvent.click(dialog.getByRole("button", { name: "Previous" }));
    expect(dialog.queryByText(line)).toBeNull();
    expect(
      dialog.getByRole("button", { name: "Approve" }).hasAttribute("disabled"),
    ).toBe(false);
  });

  test.each(RUNNING)(
    "keeps its order, and everything on, while the plan is %s",
    async (state) => {
      servePlan(state);
      render(
        <>
          <NeedsYou
            dashboard={makeDashboard([
              held("a", "Alpha"),
              run("one"),
              QUESTION,
            ])}
          />
          <OrgPlanProbe />
        </>,
      );
      await waitFor(() =>
        expect(screen.getByTestId("org-plan").textContent).toBe(state),
      );

      expect(listed("Alpha", "Step one", QUESTION.title)).toEqual([
        "Alpha",
        "Step one",
        QUESTION.title,
      ]);
      expect(isOff("Approve: Step one")).toBe(false);
      expect(isOff(/^Approve: .*Alpha/)).toBe(false);
      expect(screen.queryByText(/ until Acme/)).toBeNull();
    },
  );

  test("says the same on an expert's own page", async () => {
    servePlan("ended");
    server.use(
      getGetHomeDashboardMockHandler(
        makeDashboard([held("a", "Alpha"), run("one"), QUESTION]),
      ),
    );
    render(<ExpertNeedsYouSection expert={{ id: ada.id } as Expert} />);

    const line = `These wait ${WAITS.ended}`;
    await screen.findByText(line);
    expect(listed("Alpha", "Step one", QUESTION.title, line)).toEqual([
      line,
      "Alpha",
      "Step one",
      QUESTION.title,
    ]);
    expect(screen.getByRole("link", { name: "Answer" })).toBeDefined();
    expect(isOff(/^Approve: .*Alpha/)).toBe(true);
    expect(isOff("Decline: Step one")).toBe(true);
  });
});

describe("what comes next", () => {
  const NEXT = new Date(Date.now() + 3 * 3_600_000 + 60_000);
  const RENEWED = "Paused until the plan is renewed";
  const HAS_ONE = "Paused until Acme has a plan";

  test.each([
    ["ended", RENEWED, RENEWED, RENEWED],
    [
      "canceled",
      HAS_ONE,
      /^in 3h.*, if Acme has a plan by then$/,
      /^Next run in 3h.*, if Acme has a plan by then$/,
    ],
    [
      "none",
      HAS_ONE,
      /^in 3h.*, if Acme has a plan by then$/,
      /^Next run in 3h.*, if Acme has a plan by then$/,
    ],
  ])(
    "promises no run while the plan is %s",
    async (state, workflow, chat, expert) => {
      servePlan(state as OrgPlanResponse["state"]);
      render(
        <>
          <section aria-label="workflow">
            <UpcomingRow
              item={{ id: "1", title: "A", kind: "agent", next_run_time: NEXT }}
            />
          </section>
          <section aria-label="chat">
            <UpcomingRow
              item={{
                id: "2",
                title: "B",
                kind: "followup",
                next_run_time: NEXT,
              }}
            />
          </section>
          <section aria-label="expert">
            <AgentRow
              agent={{
                expert: ada,
                status: "ready",
                detail: "Ready.",
                next_run_time: NEXT,
              }}
            />
          </section>
        </>,
      );

      for (const [name, words] of [
        ["workflow", workflow],
        ["chat", chat],
        ["expert", expert],
      ] as const)
        expect(
          await within(screen.getByRole("region", { name })).findByText(words),
        ).toBeDefined();
    },
  );
});
