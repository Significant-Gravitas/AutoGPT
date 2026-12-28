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
