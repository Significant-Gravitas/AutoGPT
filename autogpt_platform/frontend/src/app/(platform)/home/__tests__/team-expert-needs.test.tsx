import { getGetV1GetUserTimezoneMockHandler } from "@/app/api/__generated__/endpoints/auth/auth.msw";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import type { ReactNode } from "react";
import { expect, onTestFinished, test, vi } from "vitest";
import { useGetHomeDashboard } from "@/app/api/__generated__/endpoints/home/home";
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
import * as analytics from "@/services/experts/experts-analytics";
import { AttentionRowActions } from "../components/NeedsYou/components/AttentionRowActions";

const EXPERT = "*/api/orgs/org/workspaces/team/experts/maria";
const PROMPT = "Sum up the week from Linear.\nNo more than ten lines.";
const NOTICE =
  "It runs on your usage in Acme. It may use Linear (linear). Its instructions let it open news.example.com.";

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
      paused_by_a_person: false,
    },
  };
}

function show(item: HomeAttentionItem, beside?: ReactNode) {
  render(
    <>
      {beside}
      <AttentionRowActions
        item={item}
        isProcessing={false}
        offReason={null}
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
    const tracked = vi.spyOn(analytics, "trackFunnel");
    show(need(action, title));
    expect(screen.queryByRole("link")).toBeNull();
    await userEvent.click(
      screen.getByRole("button", { name: `${label}: ${title}` }),
    );
    await screen.findByText(done);
    expect(calls).toHaveLength(1);
    expect(tracked).toHaveBeenCalledWith(
      "home_attention_actioned",
      expect.objectContaining({ action, surface: "home" }),
    );
  },
);

test("nothing waits for Home to be read again", async () => {
  let release = () => {};
  const released = new Promise<void>((resolve) => {
    release = resolve;
  });
  server.use(
    http.get("*/api/home", async () => {
      await released;
      return HttpResponse.json({});
    }),
  );
  function Home() {
    useGetHomeDashboard();
    return null;
  }
  answers("/resume", {});
  try {
    show(need("resume", "Maria is paused"), <Home />);
    const button = screen.getByRole("button", { name: /^Resume/ });
    await userEvent.click(button);
    await screen.findByText("Resumed");
    await waitFor(() => expect(button.hasAttribute("disabled")).toBe(false));
  } finally {
    release();
  }
});

test("a refusal says why", async () => {
  answers("/resume", { detail: "Your role doesn't let you." }, 403);
  show(need("resume", "Maria is paused"));
  await userEvent.click(screen.getByRole("button", { name: /^Resume/ }));
  await screen.findByText("That didn't work");
});

test("a pause that somebody wanted is ended only after a question", async () => {
  const calls = answers("/resume", {});
  const paused = need("resume", "Maria is paused");
  paused.description = "Grace paused it, from outside the team.";
  if (paused.team_expert) paused.team_expert.paused_by_a_person = true;
  show(paused);
  await userEvent.click(screen.getByRole("button", { name: /^Resume/ }));

  const dialog = await screen.findByRole("dialog");
  expect(dialog.textContent).toContain("Resume Maria?");
  expect(dialog.textContent).toContain(
    "Grace paused it, from outside the team.",
  );
  expect(dialog.textContent).toContain("its limits count from zero");
  expect(calls).toHaveLength(0);
  await userEvent.click(within(dialog).getByRole("button", { name: "Resume" }));
  await screen.findByText("Resumed");
  expect(calls).toHaveLength(1);
  await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
});

test("a routine that changed meanwhile is shown again, and that is taken over", async () => {
  let version = "first";
  const asked: unknown[] = [];
  server.use(
    http.get(`${EXPERT}/routines`, () =>
      HttpResponse.json({
        routines: [
          {
            id: "digest",
            expert_id: "maria",
            title: "Digest",
            prompt: version === "first" ? PROMPT : "Something else.",
            crons: ["0 9 * * 1"],
            timezone: "Europe/Berlin",
            asks: [],
            enabled: true,
            version,
            notice: NOTICE,
          },
        ],
        permissions: {},
      }),
    ),
    http.post(`${EXPERT}/routines/digest/enable`, async ({ request }) => {
      asked.push(await request.json());
      if (asked.length > 1)
        return HttpResponse.json({ routine: {}, notice: NOTICE });
      version = "second";
      return HttpResponse.json(
        { detail: "Somebody has changed this routine meanwhile." },
        { status: 409 },
      );
    }),
  );
  show(need("take_over", "“Digest” needs someone responsible"));
  await userEvent.click(screen.getByRole("button", { name: /^Take it over/ }));
  const dialog = await screen.findByRole("dialog");
  await within(dialog).findByText(/Sum up the week/);
  const takeOver = within(dialog).getByRole("button", { name: "Take it over" });

  await userEvent.click(takeOver);
  await within(dialog).findByText("Something else.");
  within(dialog).getByText(/It has changed since you opened this/);

  // Opened again, it is simply how it is.
  await userEvent.click(
    within(dialog).getByRole("button", { name: "Not now" }),
  );
  await userEvent.click(screen.getByRole("button", { name: /^Take it over:/ }));
  await screen.findByText("Something else.");
  expect(screen.queryByText(/It has changed since/)).toBeNull();

  await userEvent.click(
    within(await screen.findByRole("dialog")).getByRole("button", {
      name: "Take it over",
    }),
  );
  await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
  expect(asked).toEqual([{ version: "first" }, { version: "second" }]);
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
            version: "first",
            notice: NOTICE,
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
  // The accounts it uses and the addresses it opens stand there as well.
  // A sentence to a line.
  expect(
    within(dialog)
      .getAllByRole("listitem")
      .map((sentence) => sentence.textContent),
  ).toEqual(NOTICE.split(/(?<=\.) (?=It)/));
  expect(dialog.textContent).toContain("Europe/Berlin");
  expect(calls).toHaveLength(0);

  await userEvent.click(
    within(dialog).getByRole("button", { name: "Take it over" }),
  );
  await screen.findByText("It runs on your usage in Acme.");
  expect(calls).toHaveLength(1);
  await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
});

test.each([
  ["Home says so", true],
  ["it passed since Home was read", false],
])(
  "a routine whose single time has passed is given a new one: %s",
  async (_, needs_a_new_time) => {
    vi.useFakeTimers({ toFake: ["Date"], now: new Date(2026, 11, 31, 12, 0) });
    onTestFinished(() => void vi.useRealTimers());
    server.use(
      http.get(`${EXPERT}/routines`, () =>
        HttpResponse.json({
          routines: [
            {
              id: "digest",
              expert_id: "maria",
              title: "Digest",
              prompt: PROMPT,
              crons: [],
              run_at: new Date(2026, 11, 31, 6, 0).toISOString(),
              asks: [],
              enabled: true,
              version: "first",
              notice: NOTICE,
            },
          ],
          permissions: {},
        }),
      ),
    );
    const calls = answers("/routines/digest/enable", {
      routine: {},
      notice: NOTICE,
    });
    const item = need("take_over", "“Digest” needs someone responsible");
    if (item.team_expert) item.team_expert.needs_a_new_time = needs_a_new_time;
    show(item);
    await userEvent.click(
      screen.getByRole("button", { name: /^Take it over/ }),
    );
    const dialog = await screen.findByRole("dialog");
    expect(
      await within(dialog).findByText(/^Was due once, on Dec 31 at 6:00\sAM$/),
    ).toBeDefined();
    const field = within(dialog).getByLabelText("New time");
    const takeOver = within(dialog).getByRole("button", {
      name: "Take it over",
    });
    const tooLate = "That time has already passed. Give a future one.";

    // Tomorrow at the hour it had.
    expect(field.textContent).toMatch(/Jan 1, 2027 6:00\sAM/);
    expect(takeOver.hasAttribute("disabled")).toBe(false);

    // A day keeps that hour, which is over today.
    await userEvent.click(field);
    // The calendar opens on the month of the time in the field.
    expect(
      await screen.findByRole("grid", { name: "January 2027" }),
    ).toBeDefined();
    await userEvent.click(
      await screen.findByRole("button", { name: /^Today/ }),
    );
    expect(await within(dialog).findByText(tooLate)).toBeDefined();
    expect(field.textContent).toMatch(/Dec 31, 2026 6:00\sAM/);
    expect(takeOver.hasAttribute("disabled")).toBe(true);

    // While it is being changed nothing is wrong yet.
    await userEvent.click(field);
    expect(within(dialog).queryByText(tooLate)).toBeNull();
    await userEvent.click(
      await screen.findByRole("button", { name: /January 2nd, 2027$/ }),
    );
    expect(within(dialog).queryByText(tooLate)).toBeNull();
    await userEvent.click(takeOver);
    await waitFor(() => expect(calls).toHaveLength(1));
    expect(await calls[0].json()).toEqual({
      version: "first",
      run_at: new Date(2027, 0, 2, 6, 0).toISOString(),
    });
  },
);

test("the new time is tomorrow at its hour where the reader is", async () => {
  vi.useFakeTimers({
    toFake: ["Date"],
    now: new Date("2026-12-31T12:00:00Z"),
  });
  onTestFinished(() => void vi.useRealTimers());
  server.use(
    getGetV1GetUserTimezoneMockHandler({ timezone: "Asia/Kolkata" }),
    http.get(`${EXPERT}/routines`, () =>
      HttpResponse.json({
        routines: [
          {
            id: "digest",
            expert_id: "maria",
            title: "Digest",
            prompt: PROMPT,
            crons: [],
            run_at: "2026-12-31T00:30:00Z",
            asks: [],
            enabled: true,
            version: "first",
            notice: NOTICE,
          },
        ],
        permissions: {},
      }),
    ),
  );
  const calls = answers("/routines/digest/enable", {
    routine: {},
    notice: NOTICE,
  });
  show(need("take_over", "“Digest” needs someone responsible"));
  await userEvent.click(screen.getByRole("button", { name: /^Take it over/ }));
  const dialog = await screen.findByRole("dialog");
  expect(
    await within(dialog).findByText(/^Was due once, on Dec 31 at 6:00\sAM$/),
  ).toBeDefined();
  expect(within(dialog).getByLabelText("New time").textContent).toMatch(
    /Jan 1, 2027 6:00\sAM/,
  );
  await userEvent.click(
    within(dialog).getByRole("button", { name: "Take it over" }),
  );
  await waitFor(() => expect(calls).toHaveLength(1));
  expect(await calls[0].json()).toEqual({
    version: "first",
    run_at: "2027-01-01T00:30:00.000Z",
  });
});

test("no new time is set before the reader's time zone is known", async () => {
  server.use(
    http.get("*/api/auth/user/timezone", () =>
      HttpResponse.json({ detail: "Down" }, { status: 500 }),
    ),
    http.get(`${EXPERT}/routines`, () =>
      HttpResponse.json({
        routines: [
          {
            id: "digest",
            expert_id: "maria",
            title: "Digest",
            prompt: PROMPT,
            crons: [],
            run_at: "2026-06-30T05:00:00Z",
            asks: [],
            enabled: true,
            version: "first",
            notice: NOTICE,
          },
        ],
        permissions: {},
      }),
    ),
  );
  show(need("take_over", "“Digest” needs someone responsible"));
  await userEvent.click(screen.getByRole("button", { name: /^Take it over/ }));
  const dialog = await screen.findByRole("dialog");
  expect(
    await within(dialog).findByText(
      "Couldn't load your time zone, so no time can be set.",
    ),
  ).toBeDefined();
  expect(
    within(dialog)
      .getByRole("button", { name: "Take it over" })
      .hasAttribute("disabled"),
  ).toBe(true);
});

test("the browser's zone is saved first for somebody who has set none", async () => {
  let stored = "not-set";
  const resolved = Intl.DateTimeFormat().resolvedOptions();
  const browser = vi
    .spyOn(Intl.DateTimeFormat.prototype, "resolvedOptions")
    .mockReturnValue({ ...resolved, timeZone: "America/New_York" });
  onTestFinished(() => browser.mockRestore());
  server.use(
    http.get("*/api/auth/user/timezone", () =>
      HttpResponse.json({ timezone: stored }),
    ),
    http.post("*/api/auth/user/timezone", async ({ request }) => {
      ({ timezone: stored } = (await request.json()) as { timezone: string });
      return HttpResponse.json({ timezone: stored });
    }),
    http.get(`${EXPERT}/routines`, () =>
      HttpResponse.json({
        routines: [
          {
            id: "digest",
            expert_id: "maria",
            title: "Digest",
            prompt: PROMPT,
            crons: [],
            run_at: "2026-06-30T05:00:00Z",
            asks: [],
            enabled: true,
            version: "first",
            notice: NOTICE,
          },
        ],
        permissions: {},
      }),
    ),
  );
  show(need("take_over", "“Digest” needs someone responsible"));
  await userEvent.click(screen.getByRole("button", { name: /^Take it over/ }));
  const dialog = await screen.findByRole("dialog");
  const field = await within(dialog).findByLabelText("New time");
  expect(stored).toBe("America/New_York");
  // 5:00 in UTC is 1:00 there in summer.
  expect(field.textContent).toMatch(/1:00\sAM/);
  expect(
    within(dialog)
      .getByRole("button", { name: "Take it over" })
      .hasAttribute("disabled"),
  ).toBe(false);
});

test("one that was moved to a time to come, after Home was read, keeps it", async () => {
  server.use(
    http.get(`${EXPERT}/routines`, () =>
      HttpResponse.json({
        routines: [
          {
            id: "digest",
            title: "Digest",
            prompt: PROMPT,
            crons: [],
            run_at: new Date(Date.now() + 86_400_000).toISOString(),
            version: "first",
            notice: NOTICE,
          },
        ],
        permissions: {},
      }),
    ),
  );
  const calls = answers("/routines/digest/enable", {
    routine: {},
    notice: NOTICE,
  });
  const item = need("take_over", "“Digest” needs someone responsible");
  if (item.team_expert) item.team_expert.needs_a_new_time = true;
  show(item);
  await userEvent.click(screen.getByRole("button", { name: /^Take it over/ }));
  const dialog = await screen.findByRole("dialog");
  await within(dialog).findByText(/Sum up the week/);
  expect(within(dialog).getByText(/^Once, on /)).toBeDefined();
  expect(within(dialog).queryByLabelText("New time")).toBeNull();
  await userEvent.click(
    within(dialog).getByRole("button", { name: "Take it over" }),
  );
  await waitFor(() => expect(calls).toHaveLength(1));
  expect(await calls[0].json()).toEqual({ version: "first" });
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
