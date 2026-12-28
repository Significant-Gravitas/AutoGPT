import {
  getPostV1CreateExecutionScheduleMockHandler,
  getPostV1CreateExecutionScheduleResponseMock,
} from "@/app/api/__generated__/endpoints/schedules/schedules.msw";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import type { ScheduleCreationRequest } from "@/app/api/__generated__/models/scheduleCreationRequest";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import { render, screen, waitFor } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, test, vi } from "vitest";
import { ScheduleAgentModal } from "../ScheduleAgentModal";

const agent = {
  id: "lib-1",
  graph_id: "graph-xyz",
  graph_version: 1,
  name: "My agent",
  recommended_schedule_cron: null,
} as unknown as LibraryAgent;

function captureSentCrons() {
  const crons: string[] = [];
  server.use(
    getPostV1CreateExecutionScheduleMockHandler(async ({ request }) => {
      const body = (await request.json()) as ScheduleCreationRequest;
      crons.push(body.cron);
      return getPostV1CreateExecutionScheduleResponseMock({ cron: body.cron });
    }),
  );
  return crons;
}

async function openCustomInterval(user: ReturnType<typeof userEvent.setup>) {
  render(
    <ScheduleAgentModal
      isOpen
      onClose={vi.fn()}
      agent={agent}
      inputValues={{}}
      inputCredentials={{}}
    />,
  );
  await user.click(await screen.findByRole("combobox", { name: "Repeats" }));
  await user.click(await screen.findByRole("option", { name: "Custom" }));
  return screen.getByRole<HTMLInputElement>("spinbutton", { name: "Every" });
}

async function chooseUnit(
  user: ReturnType<typeof userEvent.setup>,
  unit: "Minutes" | "Hours" | "Days",
) {
  await user.click(screen.getByRole("combobox", { name: "Interval" }));
  await user.click(await screen.findByRole("option", { name: unit }));
}

const UNEVEN_MINUTES = "Use a number that divides 60, such as 10, 15, 20 or 30";

function renderRecommended(cron: string) {
  render(
    <ScheduleAgentModal
      isOpen
      onClose={vi.fn()}
      agent={{ ...agent, recommended_schedule_cron: cron }}
      inputValues={{}}
      inputCredentials={{}}
    />,
  );
}

function scheduleButton() {
  return screen.getByRole("button", { name: "Schedule" });
}

describe("ScheduleAgentModal custom interval (#15275)", () => {
  test.each([
    "*/45 * * * *",
    "0,45 * * * *",
    "0 8 * * 1/8",
    "0 8 * * 1-5",
    "0 8 * * 1,1,1,1,1,1,1,1,1",
  ])(
    "sends an untouched recommendation without changing its timing (%s)",
    async (cron) => {
      const user = userEvent.setup();
      const crons = captureSentCrons();
      render(
        <ScheduleAgentModal
          isOpen
          onClose={vi.fn()}
          agent={{ ...agent, recommended_schedule_cron: cron }}
          inputValues={{}}
          inputCredentials={{}}
        />,
      );
      await screen.findByRole("combobox", { name: "Repeats" });
      expect(screen.queryByText(UNEVEN_MINUTES)).toBeNull();
      await user.click(scheduleButton());
      await waitFor(() => expect(crons).toEqual([cron]));
    },
  );

  test("retyping a kept uneven recommendation brings the error back", async () => {
    const user = userEvent.setup();
    const crons = captureSentCrons();
    renderRecommended("*/45 * * * *");
    const field = await screen.findByRole<HTMLInputElement>("spinbutton", {
      name: "Every",
    });
    expect(screen.queryByText(UNEVEN_MINUTES)).toBeNull();
    await user.clear(field);
    await user.type(field, "15");
    await user.clear(field);
    await user.type(field, "45");
    expect(screen.getByText(UNEVEN_MINUTES)).toBeDefined();
    expect(field.getAttribute("aria-invalid")).toBe("true");
    expect(scheduleButton()).toHaveProperty("disabled", true);
    await user.click(scheduleButton());
    expect(crons).toEqual([]);
  });

  test.each([
    ["Minutes", "60", "0 * * * *"],
    ["Hours", "24", "0 0 * * *"],
    ["Days", "30", "0 9 */30 * *"],
    ["Minutes", "15", "*/15 * * * *"],
  ] as const)(
    "every %s %s sends %s, a cron the scheduler accepts",
    async (unit, value, cron) => {
      const user = userEvent.setup();
      const crons = captureSentCrons();
      const field = await openCustomInterval(user);
      await chooseUnit(user, unit);

      await user.clear(field);
      await user.type(field, value);
      await user.click(scheduleButton());

      await waitFor(() => expect(crons).toEqual([cron]));
    },
  );

  test("keeps 45 minutes visible but only sends a corrected interval (#17731)", async () => {
    const user = userEvent.setup();
    const crons = captureSentCrons();
    const field = await openCustomInterval(user);

    await user.clear(field);
    expect(field.value).toBe("");
    await user.type(field, "45");
    expect(field.value).toBe("45");
    expect(screen.getByText(UNEVEN_MINUTES)).toBeDefined();
    expect(scheduleButton()).toHaveProperty("disabled", true);
    await user.click(scheduleButton());

    await user.clear(field);
    await user.type(field, "30");
    expect(screen.queryByText(UNEVEN_MINUTES)).toBeNull();
    await user.click(scheduleButton());

    await waitFor(() => expect(crons).toEqual(["*/30 * * * *"]));
  });

  test("flags an interval above the unit's range as it is typed, without rewriting it, and sends nothing until it is fixed", async () => {
    const user = userEvent.setup();
    const crons = captureSentCrons();
    const field = await openCustomInterval(user);
    await chooseUnit(user, "Days");

    await user.clear(field);
    await user.type(field, "31");
    expect(field.value).toBe("31");
    expect(screen.getByText("Enter 1 to 30 days")).toBeDefined();
    expect(scheduleButton()).toHaveProperty("disabled", true);
    await user.click(scheduleButton());

    await user.clear(field);
    await user.type(field, "30");
    expect(screen.queryByText("Enter 1 to 30 days")).toBeNull();
    await user.click(scheduleButton());

    await waitFor(() => expect(crons).toEqual(["0 9 */30 * *"]));
  });

  test("an emptied field is flagged only once the user leaves it", async () => {
    const user = userEvent.setup();
    const field = await openCustomInterval(user);

    await user.clear(field);
    expect(screen.queryByText("Enter 1 to 60 minutes")).toBeNull();
    await user.tab();

    expect(screen.getByText("Enter 1 to 60 minutes")).toBeDefined();
    expect(field.value).toBe("");
    expect(scheduleButton()).toHaveProperty("disabled", true);
  });

  test("flags a prefilled interval that is already out of range", async () => {
    render(
      <ScheduleAgentModal
        isOpen
        onClose={vi.fn()}
        agent={{ ...agent, recommended_schedule_cron: "*/90 * * * *" }}
        inputValues={{}}
        inputCredentials={{}}
      />,
    );

    const field = await screen.findByRole<HTMLInputElement>("spinbutton", {
      name: "Every",
    });
    expect(field.value).toBe("90");
    expect(await screen.findByText("Enter 1 to 60 minutes")).toBeDefined();
    expect(field.getAttribute("aria-invalid")).toBe("true");
    expect(scheduleButton()).toHaveProperty("disabled", true);
  });

  test("a unit change re-checks the interval instead of changing it", async () => {
    const user = userEvent.setup();
    const crons = captureSentCrons();
    const field = await openCustomInterval(user);

    await user.clear(field);
    await user.type(field, "45");
    await chooseUnit(user, "Hours");

    expect(field.value).toBe("45");
    expect(screen.getByText("Enter 1 to 24 hours")).toBeDefined();
    expect(scheduleButton()).toHaveProperty("disabled", true);
    await user.click(scheduleButton());

    await user.clear(field);
    await user.type(field, "12");
    await user.click(scheduleButton());
    await waitFor(() => expect(crons).toEqual(["0 */12 * * *"]));
  });
});

describe("ScheduleAgentModal recommended schedule the fields can't show", () => {
  test.each([
    // Weekly at 9:00 AM in the fields, but every minute 9:00-9:59.
    ["* 9 * * 1-5", "0 9 * * 1,2,3,4,5"],
    // Daily at 09:00 in the fields, but every hour from 9:00 to 17:00.
    ["0 9-17 * * *", "0 9 * * *"],
    // Daily in the fields, but only on a 1st that falls on a weekday.
    ["0 9 1 * 1-5", "0 9 * * *"],
    // A step the scheduler refuses, which the fields show as Daily.
    ["30/45 * * * *", "0 9 * * *"],
  ])(
    "sends what the fields show for %s, which can't be said exactly",
    async (cron, shown) => {
      const user = userEvent.setup();
      const crons = captureSentCrons();
      renderRecommended(cron);
      await screen.findByRole("combobox", { name: "Repeats" });
      expect(screen.queryByText(/Uses the suggested schedule/)).toBeNull();
      await user.click(scheduleButton());
      await waitFor(() => expect(crons).toEqual([shown]));
    },
  );

  test("says a kept every-minute recommendation runs every minute, though the fields show Every Hour", async () => {
    const user = userEvent.setup();
    const crons = captureSentCrons();
    renderRecommended("0-59 * * * *");
    expect(
      await screen.findByText("Uses the suggested schedule: Every minute"),
    ).toBeDefined();
    await user.click(scheduleButton());
    await waitFor(() => expect(crons).toEqual(["0-59 * * * *"]));
  });

  test("says a kept recommendation with two times a day runs at both", async () => {
    const user = userEvent.setup();
    const crons = captureSentCrons();
    renderRecommended("0 9,17 * * *");
    expect(
      await screen.findByText(
        "Uses the suggested schedule: Every day at 09:00, 17:00",
      ),
    ).toBeDefined();
    await user.click(scheduleButton());
    await waitFor(() => expect(crons).toEqual(["0 9,17 * * *"]));
  });

  test("says a kept uneven hour step restarts at midnight", async () => {
    const user = userEvent.setup();
    const crons = captureSentCrons();
    renderRecommended("0 0-23/5 * * *");
    expect(
      await screen.findByText(
        "Uses the suggested schedule: Every 5 hours, restarting at 00:00 each day",
      ),
    ).toBeDefined();
    await user.click(scheduleButton());
    await waitFor(() => expect(crons).toEqual(["0 0-23/5 * * *"]));
  });

  test.each([
    "0 8 * * 5,1",
    "0 8 * * mon,fri",
    "0 8 * * 5-1",
    "0 8 * * 1,1,5",
    "0 8 * * MON-FRI",
    "0 8 * * 1-7/2",
    "0 8 * * 0-6",
    "0 8 * * 1-7",
    "0 8 * * SUN-SAT",
    "0 */5 * * *",
    "0 9 */2 * *",
  ])("%s, which the fields show as it is, gets no note", async (cron) => {
    const user = userEvent.setup();
    const crons = captureSentCrons();
    renderRecommended(cron);
    await screen.findByRole("combobox", { name: "Repeats" });
    expect(screen.queryByText(/Uses the suggested schedule/)).toBeNull();
    await user.click(scheduleButton());
    await waitFor(() => expect(crons).toEqual([cron]));
  });

  test.each([
    // Every day of the month: the picker shows All Days, with no day toggles.
    ["0 9 */30,*/1 * *", []],
    ["0 9 */10,5 * *", ["1", "5", "11", "21", "31"]],
  ])(
    "a day list starting with a step, %s, opens as the days it runs on, not as a custom interval",
    async (cron, days) => {
      const user = userEvent.setup();
      const crons = captureSentCrons();
      renderRecommended(cron);
      expect(
        (await screen.findByRole("combobox", { name: "Repeats" })).textContent,
      ).toBe("Monthly");
      expect(screen.queryByRole("spinbutton", { name: "Every" })).toBeNull();
      expect(screen.queryByText(/NaN|30 days/)).toBeNull();
      // The fields show every day the schedule runs on, so nothing else is kept.
      expect(screen.queryByText(/Uses the suggested schedule/)).toBeNull();
      expect(
        screen
          .queryAllByRole("checkbox", { checked: true })
          .map((day) => day.textContent),
      ).toEqual(days);
      await user.click(scheduleButton());
      await waitFor(() => expect(crons).toEqual([cron]));
    },
  );

  test("a recommendation on all seven days opens as Daily", async () => {
    renderRecommended("0 8 * * 0-6");
    expect(
      (await screen.findByRole("combobox", { name: "Repeats" })).textContent,
    ).toBe("Daily");
  });

  test("a weekday range the fields show as it is gets no note", async () => {
    const user = userEvent.setup();
    const crons = captureSentCrons();
    renderRecommended("0 8 * * 1-5");
    await screen.findByRole("combobox", { name: "Repeats" });
    expect(screen.queryByText(/Uses the suggested schedule/)).toBeNull();
    await user.click(scheduleButton());
    await waitFor(() => expect(crons).toEqual(["0 8 * * 1-5"]));
  });

  test("editing a kept recommendation drops the note and sends the fields", async () => {
    const user = userEvent.setup();
    const crons = captureSentCrons();
    renderRecommended("0 9,17 * * *");
    await screen.findByText(/Uses the suggested schedule/);
    await user.click(screen.getByRole("combobox", { name: "Repeats" }));
    await user.click(await screen.findByRole("option", { name: "Custom" }));
    expect(screen.queryByText(/Uses the suggested schedule/)).toBeNull();
    const field = screen.getByRole<HTMLInputElement>("spinbutton", {
      name: "Every",
    });
    await user.clear(field);
    await user.type(field, "30");
    await user.click(scheduleButton());
    await waitFor(() => expect(crons).toEqual(["*/30 * * * *"]));
  });
});

describe("ScheduleAgentModal team", () => {
  afterEach(() => {
    delete process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS;
  });

  test("schedules a saved workflow in its own team, with no team to choose", async () => {
    process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS = "true";
    useOrgTeamStore.setState({
      activeOrgID: "org-1",
      activeTeamID: null,
      orgs: [
        {
          id: "org-1",
          name: "Acme",
          slug: "acme",
          avatarUrl: null,
          isPersonal: false,
          memberCount: 3,
        },
      ],
      teams: ["team-a", "team-b"].map((id) => ({
        id,
        name: id,
        slug: id,
        isDefault: false,
        joinPolicy: "OPEN",
        orgId: "org-1",
      })),
      isLoaded: true,
    });
    const sent: { org: string | null; team: string | null }[] = [];
    server.use(
      getPostV1CreateExecutionScheduleMockHandler(async ({ request }) => {
        sent.push({
          org: request.headers.get("X-Org-Id"),
          team: request.headers.get("X-Team-Id"),
        });
        return getPostV1CreateExecutionScheduleResponseMock({});
      }),
    );
    const user = userEvent.setup();
    render(
      <ScheduleAgentModal
        isOpen
        onClose={vi.fn()}
        agent={
          {
            ...agent,
            organization_id: "org-1",
            team_id: "team-b",
          } as LibraryAgent
        }
        inputValues={{}}
        inputCredentials={{}}
      />,
    );

    await screen.findByRole("combobox", { name: "Repeats" });
    expect(screen.queryByRole("combobox", { name: "Team" })).toBeNull();
    await user.click(scheduleButton());
    await waitFor(() =>
      expect(sent).toEqual([{ org: "org-1", team: "team-b" }]),
    );
  });
});
