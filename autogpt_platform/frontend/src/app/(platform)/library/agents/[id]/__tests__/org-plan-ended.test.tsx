import { getGetV1GetUserTimezoneMockHandler } from "@/app/api/__generated__/endpoints/auth/auth.msw";
import { getGetV2GetLibraryAgentResponseMock } from "@/app/api/__generated__/endpoints/library/library.msw";
import type { GraphExecutionJobInfo } from "@/app/api/__generated__/models/graphExecutionJobInfo";
import { server } from "@/mocks/mock-server";
import {
  ACME,
  PlanStateProbe,
  planStatus,
  READ_ONLY_REASON,
  workInAcme,
} from "@/tests/integrations/org-plan-status";
import { render, screen, waitFor } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeAll, describe, expect, test, vi } from "vitest";
import { RunAgentModal } from "../components/NewAgentLibraryView/components/modals/RunAgentModal/RunAgentModal";
import { SelectedScheduleView } from "../components/NewAgentLibraryView/components/selected-views/SelectedScheduleView/SelectedScheduleView";
import { ScheduleListItem } from "../components/NewAgentLibraryView/components/sidebar/SidebarRunsList/components/ScheduleListItem";

// Acme's plan has ended, so its workflows are read-only: they still open,
// and Run, Simulate and Schedule say why they're off. Its schedules wait.

vi.mock("@/lib/hooks/useBreakpoint", () => ({
  useBreakpoint: () => "lg",
  isLargeScreen: () => true,
}));

beforeAll(() => {
  if (!globalThis.ResizeObserver) {
    globalThis.ResizeObserver = class {
      observe() {}
      unobserve() {}
      disconnect() {}
    };
  }
});

afterEach(() => {
  vi.useRealTimers();
});

const agent = getGetV2GetLibraryAgentResponseMock({
  id: "library-agent",
  graph_id: "graph-1",
  graph_version: 1,
  name: "Weekly report",
  has_external_trigger: false,
  trigger_setup_info: null,
  input_schema: { type: "object", properties: {} },
  credentials_input_schema: { type: "object", properties: {} },
  organization_id: ACME.id,
  team_id: null,
});

const schedule = {
  id: "schedule-1",
  name: "Every Monday",
  user_id: "user-1",
  graph_id: "graph-1",
  graph_version: 1,
  cron: "0 9 * * 1",
  timezone: "UTC",
  next_run_time: "2027-01-11T09:00:00Z",
  input_data: {},
  input_credentials: {},
} as unknown as GraphExecutionJobInfo;

async function openRunDialog() {
  const user = userEvent.setup();
  render(
    <>
      <RunAgentModal agent={agent} triggerSlot={<button>Open</button>} />
      <PlanStateProbe />
    </>,
  );
  await user.click(await screen.findByRole("button", { name: "Open" }));
}

function isDisabled(name: string) {
  return (screen.getByRole("button", { name }) as HTMLButtonElement).disabled;
}

describe("running a workflow once its organization's plan ended", () => {
  test("Run, Simulate and Schedule are off and say why", async () => {
    workInAcme(planStatus({ state: "ended" }));
    await openRunDialog();

    expect(await screen.findByText(READ_ONLY_REASON)).toBeDefined();
    expect(isDisabled("Start Task")).toBe(true);
    expect(isDisabled("Simulate")).toBe(true);
    expect(isDisabled("Schedule Task")).toBe(true);
  });

  test("before the end date they stay on", async () => {
    workInAcme(planStatus({ state: "ending" }));
    await openRunDialog();

    await waitFor(() =>
      expect(screen.getByTestId("plan-state").textContent).toBe("ending"),
    );
    expect(screen.queryByTestId("run-blocked-reason")).toBeNull();
    expect(isDisabled("Start Task")).toBe(false);
    expect(isDisabled("Schedule Task")).toBe(false);
  });
});

describe("a schedule once its organization's plan ended", () => {
  test("its view says it's paused until the plan is renewed", async () => {
    workInAcme(planStatus({ state: "ended" }));
    server.use(
      getGetV1GetUserTimezoneMockHandler({ timezone: "UTC" }),
      http.get("/api/proxy/api/graphs/:graphId/schedules", () =>
        HttpResponse.json([schedule]),
      ),
    );
    render(<SelectedScheduleView agent={agent} scheduleId={schedule.id} />);

    expect(await screen.findByText("This schedule is paused")).toBeDefined();
    expect(
      screen.getByText(
        `${READ_ONLY_REASON} It runs again by itself once the plan is renewed.`,
      ),
    ).toBeDefined();
    expect(screen.getByText("Paused until the plan is renewed")).toBeDefined();
    expect(screen.getByText("Paused", { exact: true })).toBeDefined();
    expect(screen.queryByText("Scheduled", { exact: true })).toBeNull();
  });

  test("the schedules list shows it as paused instead of its next run", async () => {
    workInAcme(planStatus({ state: "ended" }));
    render(<ScheduleListItem agent={agent} schedule={schedule} />);

    expect(await screen.findByText("Paused")).toBeDefined();
  });
});
