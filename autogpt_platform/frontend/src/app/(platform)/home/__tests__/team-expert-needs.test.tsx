import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { expect, test } from "vitest";
import type { HomeAttentionItem } from "@/app/api/__generated__/models/homeAttentionItem";
import type { HomeTeamExpertAction } from "@/app/api/__generated__/models/homeTeamExpertAction";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { server } from "@/mocks/mock-server";
import {
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import { AttentionRowActions } from "../components/NeedsYou/components/AttentionRowActions";

const EXPERT = "*/api/orgs/org/workspaces/team/experts/maria";
const PROMPT = "Sum up the week from Linear.\nNo more than ten lines.";

function need(
  action: HomeTeamExpertAction["action"],
  title: string,
): HomeAttentionItem {
  return {
    id: `team-${action}`,
    kind: action === "approve_more" ? "approval" : "paused",
    priority: "high",
    title,
    description: "What is wrong.",
    why_it_matters: "What it holds up.",
    expert: { id: "maria", name: "Maria", role: "Planning", avatar_url: null },
    primary_action: { label: "Open team", href: "/team" },
    team_expert: {
      action,
      organization_id: "org",
      team_id: "team",
      expert_id: "maria",
      routine_id: action === "take_over" ? "digest" : null,
    },
  };
}

function show(item: HomeAttentionItem) {
  render(
    <>
      <AttentionRowActions
        item={item}
        isProcessing={false}
        confirmDecline={false}
        onApprove={() => undefined}
        onDecline={() => undefined}
        onDeclineBlur={() => undefined}
      />
      <Toaster />
    </>,
  );
}

function answers(path: string, body: object, status = 200) {
  const calls: Request[] = [];
  server.use(
    http.post(`${EXPERT}${path}`, ({ request }) => {
      calls.push(request);
      return HttpResponse.json(body, { status });
    }),
  );
  return calls;
}

test.each([
  ["resume", "Maria is paused", "Resume", "/resume", "Resumed"],
  [
    "approve_more",
    "Maria needs approval to spend more",
    "Approve more",
    "/spending/approve",
    "Approved",
  ],
] as const)(
  "%s is one click, on the item itself",
  async (action, title, label, path, done) => {
    const calls = answers(path, {});
    show(need(action, title));
    expect(screen.queryByRole("link")).toBeNull();
    await userEvent.click(
      screen.getByRole("button", { name: `${label}: ${title}` }),
    );
    await screen.findByText(done);
    expect(calls).toHaveLength(1);
  },
);

test("a refusal says why", async () => {
  answers("/resume", { detail: "Your role doesn't let you." }, 403);
  show(need("resume", "Maria is paused"));
  await userEvent.click(screen.getByRole("button", { name: /^Resume/ }));
  await screen.findByText("That didn't work");
});

test("a routine is taken over once its instructions have been shown", async () => {
  server.use(
    http.get(`${EXPERT}/routines`, () =>
      HttpResponse.json({
        routines: [
          {
            id: "digest",
            expert_id: "maria",
            title: "Digest",
            prompt: PROMPT,
            crons: ["0 9 * * 1"],
            timezone: "Europe/Berlin",
            asks: [],
            enabled: true,
          },
        ],
        permissions: {},
      }),
    ),
  );
  const calls = answers("/routines/digest/enable", {
    routine: {},
    notice: "It runs on your usage in Acme.",
  });
  show(need("take_over", "“Digest” needs someone responsible"));
  await userEvent.click(screen.getByRole("button", { name: /^Take it over/ }));

  const dialog = await screen.findByRole("dialog");
  await within(dialog).findByText("Take over “Digest”?");
  expect(within(dialog).getByText(/Sum up the week/).textContent).toBe(PROMPT);
  expect(dialog.textContent).toContain("runs on your usage");
  expect(dialog.textContent).toContain("Europe/Berlin");
  expect(calls).toHaveLength(0);

  await userEvent.click(
    within(dialog).getByRole("button", { name: "Take it over" }),
  );
  await screen.findByText("It runs on your usage in Acme.");
  expect(calls).toHaveLength(1);
  await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
});

test("one whose instructions can't be read isn't taken over", async () => {
  server.use(
    http.get(`${EXPERT}/routines`, () =>
      HttpResponse.json({ routines: [], permissions: {} }),
    ),
  );
  show(need("take_over", "“Digest” needs someone responsible"));
  await userEvent.click(screen.getByRole("button", { name: /^Take it over/ }));
  const dialog = await screen.findByRole("dialog");
  await within(dialog).findByText(/could not be loaded/);
  expect(
    within(dialog)
      .getByRole("button", { name: "Take it over" })
      .hasAttribute("disabled"),
  ).toBe(true);
});
