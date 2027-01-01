import { getGetV1GetUserTimezoneMockHandler } from "@/app/api/__generated__/endpoints/auth/auth.msw";
import { getGetV2GetLibraryAgentResponseMock } from "@/app/api/__generated__/endpoints/library/library.msw";
import type { GraphExecution } from "@/app/api/__generated__/models/graphExecution";
import type { GraphExecutionJobInfo } from "@/app/api/__generated__/models/graphExecutionJobInfo";
import type { GraphExecutionMeta } from "@/app/api/__generated__/models/graphExecutionMeta";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { server } from "@/mocks/mock-server";
import {
  ACME,
  OrgPlanProbe,
  PERSONAL,
  planStatus,
  workInAcme,
} from "@/tests/integrations/org-plan-status";
import {
  act,
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import {
  afterEach,
  beforeAll,
  describe,
  expect,
  onTestFinished,
  test,
  vi,
} from "vitest";
import { serveChatConnections } from "@/app/(platform)/components/PlanLine/__tests__/serve-plan";
import { RunAgentModal } from "../components/NewAgentLibraryView/components/modals/RunAgentModal/RunAgentModal";
import { SelectedRunActions } from "../components/NewAgentLibraryView/components/selected-views/SelectedRunView/components/SelectedRunActions/SelectedRunActions";
import type { useSelectedRunActions } from "../components/NewAgentLibraryView/components/selected-views/SelectedRunView/components/SelectedRunActions/useSelectedRunActions";
import { SelectedScheduleActions } from "../components/NewAgentLibraryView/components/selected-views/SelectedScheduleView/components/SelectedScheduleActions/SelectedScheduleActions";
import { SelectedScheduleView } from "../components/NewAgentLibraryView/components/selected-views/SelectedScheduleView/SelectedScheduleView";
import { SelectedTemplateActions } from "../components/NewAgentLibraryView/components/selected-views/SelectedTemplateView/components/SelectedTemplateActions";
import { SelectedTriggerActions } from "../components/NewAgentLibraryView/components/selected-views/SelectedTriggerView/components/SelectedTriggerActions";
import { ScheduleActionsDropdown } from "../components/NewAgentLibraryView/components/sidebar/SidebarRunsList/components/ScheduleActionsDropdown";
import { ScheduleListItem } from "../components/NewAgentLibraryView/components/sidebar/SidebarRunsList/components/ScheduleListItem";
import { TaskActionsDropdown } from "../components/NewAgentLibraryView/components/sidebar/SidebarRunsList/components/TaskActionsDropdown";

// Acme's plan has ended, so its workflows are read-only: they still open,
// and Run, Simulate, Schedule, Run now and Rerun say why they're off. Its
// schedules wait.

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

const RUN_LINE =
  "Acme's plan ended on Jan 15. Runs start again when it's renewed.";
const OFF_REASON = "Read-only until Acme's plan is renewed";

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

async function openRunDialog(workflow: LibraryAgent = agent) {
  const user = userEvent.setup();
  render(
    <>
      <RunAgentModal agent={workflow} triggerSlot={<button>Open</button>} />
      <OrgPlanProbe />
    </>,
  );
  await user.click(await screen.findByRole("button", { name: "Open" }));
}

function isDisabled(name: string) {
  return (screen.getByRole("button", { name }) as HTMLButtonElement).disabled;
}

// What the frame around an action says of it once the frame has the focus.
async function reasonOn(name: string) {
  const frame = screen.getByRole("button", { name }).parentElement!;
  act(() => frame.focus());
  return waitFor(() => {
    const id = frame.getAttribute("aria-describedby");
    expect(id).toBeTruthy();
    return document.getElementById(id!)?.textContent;
  });
}

describe("running a workflow once its organization's plan ended", () => {
  test("Run, Simulate and Schedule are off and say why", async () => {
    workInAcme(planStatus({ state: "ended" }));
    await openRunDialog();

    expect(await screen.findByText(RUN_LINE)).toBeDefined();
    expect(isDisabled("Start Task")).toBe(true);
    expect(isDisabled("Simulate")).toBe(true);
    expect(isDisabled("Schedule Task")).toBe(true);
    for (const name of ["Start Task", "Simulate", "Schedule Task"])
      expect(await reasonOn(name)).toBe(OFF_REASON);
  });

  test("before the end date they stay on", async () => {
    workInAcme(planStatus({ state: "ending" }));
    await openRunDialog();

    await waitFor(() =>
      expect(screen.getByTestId("org-plan").textContent).toBe("active"),
    );
    expect(screen.queryByText(RUN_LINE)).toBeNull();
    expect(isDisabled("Start Task")).toBe(false);
    expect(isDisabled("Schedule Task")).toBe(false);
  });
});

describe("a workflow in an organization without a plan", () => {
  test.each([
    [
      "none",
      "Acme has no plan yet. Chats and workflows start when it has one.",
    ],
    [
      "canceled",
      "Acme's plan was canceled. Chats and workflows start again with a new plan.",
    ],
  ] as const)(
    "doesn't run, nor do its schedules, when it is %s",
    async (state, line) => {
      workInAcme(planStatus({ state: "none" }));
      serveChatConnections(false);
      server.use(
        http.get("*/api/orgs/:orgId/plan", () =>
          HttpResponse.json({
            org_id: ACME.id,
            state,
            tier: null,
            ends_at: null,
            full_access_until: null,
            seats: null,
            owner_name: "Dana",
            can_renew: false,
          }),
        ),
        getGetV1GetUserTimezoneMockHandler({ timezone: "UTC" }),
        http.get("/api/proxy/api/graphs/:graphId/schedules", () =>
          HttpResponse.json([schedule]),
        ),
      );
      await openRunDialog();
      expect(await screen.findByText(line)).toBeDefined();
      expect(isDisabled("Start Task")).toBe(true);
      cleanup();

      render(<SelectedScheduleView agent={agent} scheduleId={schedule.id} />);
      expect(
        await screen.findByText("Paused until Acme has a plan"),
      ).toBeDefined();
    },
  );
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

    expect(
      await screen.findByText(
        /^Paused because Acme's plan ended on Jan 15\. It runs again by itself once the plan is renewed\./,
      ),
    ).toBeDefined();
    expect(
      await screen.findByRole("button", { name: "Ask Dana to renew" }),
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

// The organization each view asks about is the workflow's, not the one open
// in the app: a private expert's workflow, say, runs in its owner's personal
// organization whatever is open.
const personalAgent = { ...agent, organization_id: PERSONAL.id };
const VIEWS = [
  {
    view: "the run dialog",
    async show(workflow: LibraryAgent) {
      await openRunDialog(workflow);
    },
    async readOnly() {
      expect(await screen.findByText(RUN_LINE)).toBeDefined();
      expect(isDisabled("Start Task")).toBe(true);
    },
    runnable() {
      expect(screen.queryByText(RUN_LINE)).toBeNull();
      expect(isDisabled("Start Task")).toBe(false);
    },
  },
  {
    view: "the schedules list",
    async show(workflow: LibraryAgent) {
      render(
        <>
          <ScheduleListItem agent={workflow} schedule={schedule} />
          <OrgPlanProbe />
        </>,
      );
    },
    async readOnly() {
      expect(await screen.findByText("Paused")).toBeDefined();
    },
    runnable() {
      expect(screen.queryByText("Paused")).toBeNull();
    },
  },
  {
    view: "the schedule's view",
    async show(workflow: LibraryAgent) {
      server.use(
        getGetV1GetUserTimezoneMockHandler({ timezone: "UTC" }),
        http.get("/api/proxy/api/graphs/:graphId/schedules", () =>
          HttpResponse.json([schedule]),
        ),
      );
      render(
        <>
          <SelectedScheduleView agent={workflow} scheduleId={schedule.id} />
          <OrgPlanProbe />
        </>,
      );
      expect(await screen.findByText("Every Monday")).toBeDefined();
    },
    async readOnly() {
      expect(
        await screen.findByText(/^Paused because Acme's plan ended/),
      ).toBeDefined();
    },
    runnable() {
      expect(screen.queryByText(/^Paused because/)).toBeNull();
    },
  },
];

describe.each(VIEWS)(
  "$view answers for the workflow's organization",
  (view) => {
    test("a personal workflow stays runnable while Acme, whose plan ended, is open", async () => {
      workInAcme(planStatus({ state: "ended" }));
      await view.show(personalAgent);

      // Acme's status is in, so a view asking about Acme would be off by now.
      await waitFor(() =>
        expect(screen.getByTestId("org-plan").textContent).toBe("ended"),
      );
      view.runnable();
    });

    test("Acme's workflow is read-only while a personal organization is open", async () => {
      workInAcme(planStatus({ state: "ended" }), { active: PERSONAL });
      await view.show(agent);

      await view.readOnly();
    });
  },
);

const finishedRun = {
  id: "run-1",
  graph_id: "graph-1",
  graph_version: 1,
  status: "COMPLETED",
  organization_id: ACME.id,
  team_id: null,
  inputs: {},
  credential_inputs: {},
  is_shared: false,
  share_token: null,
} as unknown as GraphExecution;

function rerunActions() {
  return {
    canRunManually: true,
    handleRunAgain: vi.fn(),
    isOpeningRerunForm: false,
    handleStopRun: vi.fn(),
    isRunningAgain: false,
    canStop: false,
    isStopping: false,
    openInBuilderHref: undefined,
    setIsCreateTemplateModalOpen: vi.fn(),
  } as unknown as ReturnType<typeof useSelectedRunActions>;
}

// The reason an action is off, as its tooltip says it once the action is
// focused.
async function reasonOnFocus() {
  const [trigger] = await screen.findAllByTestId("read-only-reason");
  act(() => trigger.focus());
  return (await screen.findByRole("tooltip")).textContent;
}

describe("running a workflow again once its organization's plan ended", () => {
  test("a schedule's Run now is off and says why", async () => {
    workInAcme(planStatus({ state: "ended" }));
    render(
      <SelectedScheduleActions
        agent={agent}
        scheduleId={schedule.id}
        schedule={schedule}
        canDelete={false}
      />,
    );

    expect(await reasonOnFocus()).toBe(OFF_REASON);
    expect(isDisabled("Run now")).toBe(true);
  });

  test("a schedule can't be edited, but still deleted", async () => {
    workInAcme(planStatus({ state: "ended" }));
    render(
      <SelectedScheduleActions
        agent={agent}
        scheduleId={schedule.id}
        schedule={schedule}
        canDelete
      />,
    );

    await waitFor(() => expect(isDisabled("Edit schedule")).toBe(true));
    expect(isDisabled("Delete schedule")).toBe(false);
  });

  test("Run now in the schedules list is off and says why", async () => {
    workInAcme(planStatus({ state: "ended" }));
    render(
      <>
        <ScheduleActionsDropdown
          agent={agent}
          schedule={schedule}
          canDelete={false}
        />
        <OrgPlanProbe />
      </>,
    );
    await waitFor(() =>
      expect(screen.getByTestId("org-plan").textContent).toBe("ended"),
    );

    // Radix DropdownMenu opens on pointerdown, not click, under happy-dom.
    fireEvent.pointerDown(screen.getByLabelText("More actions"), {
      button: 0,
    });
    const runNow = await screen.findByRole("menuitem", { name: /^Run now/ });

    expect(runNow.getAttribute("aria-disabled")).toBe("true");
    const reason = runNow.getAttribute("aria-describedby");
    expect(document.getElementById(reason ?? "")?.textContent).toBe(OFF_REASON);
    // The arrow keys reach it, so its reason is heard, with no Tab stop of
    // its own in the menu.
    fireEvent.keyDown(screen.getByRole("menu"), { key: "ArrowDown" });
    await waitFor(() => expect(document.activeElement).toBe(runNow));
    expect(screen.queryByTestId("read-only-reason")).toBeNull();
  });

  test("Rerun is off and says why", async () => {
    workInAcme(planStatus({ state: "ended" }));
    render(
      <SelectedRunActions
        agent={agent}
        run={finishedRun}
        actions={rerunActions()}
      />,
    );

    expect(await reasonOnFocus()).toBe(OFF_REASON);
    expect(isDisabled("Rerun task")).toBe(true);
    expect(isDisabled("Save task as template")).toBe(true);
  });

  test("before the end date Run now and Rerun stay on", async () => {
    workInAcme(planStatus({ state: "ending" }));
    render(
      <>
        <SelectedScheduleActions
          agent={agent}
          scheduleId={schedule.id}
          schedule={schedule}
          canDelete={false}
        />
        <SelectedRunActions
          agent={agent}
          run={finishedRun}
          actions={rerunActions()}
        />
        <OrgPlanProbe />
      </>,
    );

    await waitFor(() =>
      expect(screen.getByTestId("org-plan").textContent).toBe("active"),
    );
    expect(isDisabled("Run now")).toBe(false);
    expect(isDisabled("Rerun task")).toBe(false);
    expect(screen.queryByTestId("read-only-reason")).toBeNull();
  });
});

describe("templates and triggers once the plan ended", () => {
  const actions = [
    [
      "a template",
      ["Save changes", "Start task from template"],
      "Delete template",
      <SelectedTemplateActions
        key="template"
        agent={agent}
        templateId="preset-1"
        canStart
        onSaveChanges={vi.fn()}
        onStartTask={vi.fn()}
      />,
    ],
    [
      "a trigger",
      ["Save changes"],
      "Delete trigger",
      <SelectedTriggerActions
        key="trigger"
        agent={agent}
        triggerId="preset-1"
        onSaveChanges={vi.fn()}
      />,
    ],
  ] as const;

  test.each(actions)(
    "%s can't be saved or run, but still deleted",
    async (_, off, remove, shown) => {
      workInAcme(planStatus({ state: "ended" }));
      render(shown);

      expect(await reasonOnFocus()).toBe(OFF_REASON);
      for (const name of off) expect(isDisabled(name)).toBe(true);
      expect(isDisabled(remove)).toBe(false);
    },
  );

  test.each(actions)(
    "%s is on before the end date",
    async (_, off, _remove, shown) => {
      workInAcme(planStatus({ state: "ending" }));
      render(
        <>
          {shown}
          <OrgPlanProbe />
        </>,
      );
      await waitFor(() =>
        expect(screen.getByTestId("org-plan").textContent).toBe("active"),
      );
      for (const name of off) expect(isDisabled(name)).toBe(false);
      expect(screen.queryByTestId("read-only-reason")).toBeNull();
    },
  );

  test("a task in the list can't be saved as a template, and says why", async () => {
    workInAcme(planStatus({ state: "ended" }));
    render(
      <>
        <TaskActionsDropdown
          agent={agent}
          run={finishedRun as unknown as GraphExecutionMeta}
        />
        <OrgPlanProbe />
      </>,
    );
    await waitFor(() =>
      expect(screen.getByTestId("org-plan").textContent).toBe("ended"),
    );
    fireEvent.pointerDown(screen.getByLabelText("More actions"), {
      button: 0,
    });

    const save = await screen.findByRole("menuitem", {
      name: /^Save as template/,
    });
    await waitFor(() =>
      expect(save.getAttribute("aria-disabled")).toBe("true"),
    );
    const reason = save.getAttribute("aria-describedby");
    expect(document.getElementById(reason ?? "")?.textContent).toBe(OFF_REASON);
    expect(
      screen
        .getByRole("menuitem", { name: "Delete task" })
        .getAttribute("aria-disabled"),
    ).toBeNull();
  });
});

describe("a dialog opened before the plan is known", () => {
  // The plan's answer waits until the test lets it through.
  function holdPlan() {
    const arrival = Promise.withResolvers<void>();
    workInAcme(planStatus({ state: "ended" }));
    server.use(
      http.get("*/api/orgs/:orgId/plan", async () => {
        await arrival.promise;
        return HttpResponse.json({
          org_id: ACME.id,
          state: "ended",
          tier: "BUSINESS",
          ends_at: "2027-01-16T00:00:00Z",
          full_access_until: "2027-01-16T00:00:00Z",
          seats: null,
          seats_in_use: null,
          owner_name: "Dana",
          can_renew: false,
        });
      }),
    );
    onTestFinished(() => arrival.resolve());
    return () => arrival.resolve();
  }

  async function expectOffOnceKnown(name: string, tellPlan: () => void) {
    expect(isDisabled(name)).toBe(false);
    tellPlan();
    await waitFor(() => expect(isDisabled(name)).toBe(true));
    const frame = screen.getByRole("button", { name }).parentElement!;
    expect(frame.dataset.testid).toBe("read-only-reason");
    act(() => frame.focus());
    expect((await screen.findByRole("tooltip")).textContent).toBe(OFF_REASON);
    expect(isDisabled("Cancel")).toBe(false);
  }

  test("a schedule's editor can't save", async () => {
    const tellPlan = holdPlan();
    render(
      <SelectedScheduleActions
        agent={agent}
        scheduleId={schedule.id}
        schedule={schedule}
        canDelete
      />,
    );
    await userEvent.click(
      screen.getByRole("button", { name: "Edit schedule" }),
    );
    await screen.findByRole("button", { name: "Save" });
    await expectOffOnceKnown("Save", tellPlan);
  });

  test("a task's template can't be made", async () => {
    const tellPlan = holdPlan();
    render(
      <TaskActionsDropdown
        agent={agent}
        run={finishedRun as unknown as GraphExecutionMeta}
      />,
    );
    fireEvent.pointerDown(screen.getByLabelText("More actions"), {
      button: 0,
    });
    fireEvent.click(
      await screen.findByRole("menuitem", { name: "Save as template" }),
    );
    await userEvent.type(await screen.findByLabelText("Name"), "Weekly");
    await expectOffOnceKnown("Create Template", tellPlan);
  });

  test("a new schedule can't be made", async () => {
    const tellPlan = holdPlan();
    await openRunDialog();
    await userEvent.click(
      await screen.findByRole("button", { name: "Schedule Task" }),
    );
    await screen.findByRole("button", { name: "Schedule" });
    await expectOffOnceKnown("Schedule", tellPlan);
  });
});

describe("a schedule answers for its own organization", () => {
  test("its Paused label follows the schedule's organization, as its Run now does", async () => {
    // A personal workflow's schedule kept in Acme, whose plan ended.
    workInAcme(planStatus({ state: "ended" }), { active: PERSONAL });
    render(
      <ScheduleListItem
        agent={personalAgent}
        schedule={{ ...schedule, organization_id: ACME.id }}
      />,
    );

    expect(await screen.findByText("Paused")).toBeDefined();
  });

  test("one with no organization is never read-only, whatever is open", async () => {
    workInAcme(planStatus({ state: "ended" }));
    const unscoped = { ...agent, organization_id: null };
    render(
      <>
        <ScheduleListItem agent={unscoped} schedule={schedule} />
        <SelectedScheduleActions
          agent={unscoped}
          scheduleId={schedule.id}
          schedule={schedule}
          canDelete={false}
        />
        <OrgPlanProbe />
      </>,
    );

    // Acme's status is in, so a schedule asking about Acme would be off.
    await waitFor(() =>
      expect(screen.getByTestId("org-plan").textContent).toBe("ended"),
    );
    expect(isDisabled("Run now")).toBe(false);
    expect(screen.queryByText("Paused")).toBeNull();
  });
});
