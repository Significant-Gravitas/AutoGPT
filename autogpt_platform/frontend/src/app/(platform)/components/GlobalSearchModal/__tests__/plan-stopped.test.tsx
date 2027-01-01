import { QueryClient } from "@tanstack/react-query";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

import type { GlobalSearchResponse } from "@/app/api/__generated__/models/globalSearchResponse";
import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import { server } from "@/mocks/mock-server";
import { leaveCompany, openCompany } from "@/tests/integrations/company";
import { act, render, screen, waitFor } from "@/tests/integrations/test-utils";

import { servePlan, untilPlanDrawn } from "../../PlanLine/__tests__/serve-plan";
import { GlobalSearchModal } from "../GlobalSearchModal";

const RECENT: GlobalSearchResponse = {
  agents: [],
  files: [],
  chats: [
    {
      id: "c1",
      type: "chat_session",
      title: "Charlie chat",
      score: 0.6,
      updated_at: new Date("2026-12-01T00:00:00Z"),
    },
  ],
};
let asked: (string | null)[];

// Well past the wait for the next letter.
const SETTLED_MS = 1000;
const user = userEvent.setup({ advanceTimers: vi.advanceTimersByTime });

beforeEach(() => {
  vi.useFakeTimers({ shouldAdvanceTime: true });
  openCompany();
  asked = [];
  server.use(
    http.get("*/api/search/global", ({ request }) => {
      const word = new URL(request.url).searchParams.get("q");
      asked.push(word);
      return word
        ? HttpResponse.json({ detail: "No plan" }, { status: 402 })
        : HttpResponse.json(RECENT);
    }),
  );
});

afterEach(() => {
  leaveCompany();
  vi.useRealTimers();
});

function settle() {
  return act(() => vi.advanceTimersByTimeAsync(SETTLED_MS));
}

async function openSearch(state: OrgPlanResponse["state"]) {
  const queryClient = new QueryClient();
  const plan = servePlan(state);
  render(
    <GlobalSearchModal isOpen onClose={vi.fn()} onSelectItem={vi.fn()} />,
    { queryClient },
  );
  await screen.findByText("Charlie chat");
  await untilPlanDrawn(plan, queryClient);
  return screen.getByRole("textbox", { name: "Global search" });
}

const WHAT = "Search in your chats, workflows and files starts";

it.each<[OrgPlanResponse["state"], string]>([
  ["ended", `${WHAT} again when the plan is renewed.`],
  ["canceled", `${WHAT} again when Acme has a plan.`],
  ["none", `${WHAT} when Acme has a plan.`],
])("doesn't ask for what the server refuses (%s)", async (state, sentence) => {
  const field = await openSearch(state);
  await user.type(field, "user");

  expect(await screen.findByText(sentence)).toBeDefined();
  // The search's own entries still answer, and nothing old stands among them.
  expect(screen.getByRole("dialog").textContent).toMatch(/Copy user ID/i);
  expect(screen.queryByText("Charlie chat")).toBeNull();
  await settle();
  expect(asked).toEqual([""]);
  expect(screen.queryByText(/went wrong/)).toBeNull();

  await user.clear(field);
  expect(await screen.findByText("Charlie chat")).toBeDefined();
  expect(screen.queryByText(sentence)).toBeNull();
});

it("searches while the plan runs", async () => {
  const field = await openSearch("active");
  await user.type(field, "user");
  await waitFor(() => expect(asked).toContain("user"));
  expect(screen.queryByText(new RegExp(WHAT))).toBeNull();
});

it.each<[OrgPlanResponse["state"], string[]]>([
  ["active", ["", "user"]],
  ["ended", [""]],
])(
  "waits with a typed word until the plan is known to be %s",
  async (state, searches) => {
    const queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });
    const plan = servePlan(state);
    let tellThePlan = () => {};
    const known = new Promise<void>((resolve) => (tellThePlan = resolve));
    server.use(
      http.get("*/api/orgs/org-acme/plan", async () => {
        await known;
        // Now what `servePlan` answers.
      }),
    );
    render(
      <GlobalSearchModal isOpen onClose={vi.fn()} onSelectItem={vi.fn()} />,
      { queryClient },
    );
    await screen.findByText("Charlie chat");
    await user.type(
      screen.getByRole("textbox", { name: "Global search" }),
      "user",
    );
    await settle();
    expect(asked).toEqual([""]);

    tellThePlan();
    await untilPlanDrawn(plan, queryClient);
    await settle();
    expect(asked).toEqual(searches);
  },
);
