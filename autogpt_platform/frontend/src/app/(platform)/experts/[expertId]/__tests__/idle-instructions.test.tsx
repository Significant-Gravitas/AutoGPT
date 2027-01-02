import {
  getDeleteExpertIdleInstructionMockHandler,
  getGetExpertActivityMockHandler,
  getGetExpertIdleInstructionMockHandler,
  getGetExpertMockHandler,
  getListExpertRunsMockHandler,
  getPauseExpertIdleInstructionMockHandler,
  getResumeExpertIdleInstructionMockHandler,
  getSetExpertIdleInstructionMockHandler,
} from "@/app/api/__generated__/endpoints/experts/experts.msw";
import { getGetV1ListExecutionSchedulesForAUserMockHandler } from "@/app/api/__generated__/endpoints/schedules/schedules.msw";
import {
  getGetHomeDashboardMockHandler,
  getGetHomeDashboardResponseMock200,
} from "@/app/api/__generated__/endpoints/home/home.msw";
import { Expert } from "@/app/api/__generated__/models/expert";
import { IdleInstruction } from "@/app/api/__generated__/models/idleInstruction";
import { server } from "@/mocks/mock-server";
import {
  fireEvent,
  render,
  screen,
  waitFor,
} from "@/tests/integrations/test-utils";
import { http, HttpResponse } from "msw";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import ExpertDetailPage from "../page";

vi.mock("@/services/environment", async (importActual) => {
  const actual = await importActual<typeof import("@/services/environment")>();
  return {
    ...actual,
    environment: {
      ...actual.environment,
      getAGPTServerBaseUrl: () => "http://localhost:18006",
    },
  };
});

vi.mock("framer-motion", async (importActual) => {
  const actual = await importActual<typeof import("framer-motion")>();
  return { ...actual, useReducedMotion: () => true };
});

const toastMock = vi.hoisted(() => vi.fn());

vi.mock("@/components/molecules/Toast/use-toast", async (importOriginal) => {
  const actual =
    await importOriginal<
      typeof import("@/components/molecules/Toast/use-toast")
    >();
  return { ...actual, toast: toastMock };
});

vi.mock("next/navigation", () => ({
  useRouter: () => ({
    push: vi.fn(),
    replace: vi.fn(),
    prefetch: vi.fn(),
    back: vi.fn(),
    forward: vi.fn(),
    refresh: vi.fn(),
  }),
  usePathname: () => "/experts/expert-maria",
  useSearchParams: () => new URLSearchParams(),
  useParams: () => ({ expertId: "expert-maria" }),
  notFound: () => {
    throw new Error("NEXT_NOT_FOUND");
  },
}));

const maria: Expert = {
  id: "expert-maria",
  name: "Maria",
  avatar_url: null,
  role: "Marketing Strategist",
  bio: null,
  skills: [],
  tagline: null,
  identity: "You are Maria.",
  voice_preferences: "",
  boundaries: "",
  protected_soul_rules: [],
  is_template: false,
  source_template_id: "template-maria",
  is_archived: false,
  workflows: [
    {
      id: "wf-weekly",
      store_listing_version_id: null,
      library_agent_id: "lib-1",
      graph_id: "graph-1",
      name: "Weekly report",
      description: null,
    },
  ],
};

function makeInstruction(patch: Partial<IdleInstruction> = {}) {
  return {
    id: "idle-1",
    expert_id: "expert-maria",
    prompt: "Tidy the backlog.",
    workflow_id: null,
    workflow_name: null,
    idle_minutes: 90,
    cooldown_minutes: 240,
    paused: false,
    count_automation_activity: false,
    use_connected_services: false,
    active_days: [],
    active_start_minute: null,
    active_end_minute: null,
    active_timezone: null,
    last_run_at: null,
    last_run_session_id: null,
    last_skip_reason: null,
    created_at: new Date("2026-12-01T00:00:00Z"),
    updated_at: new Date("2026-12-01T00:00:00Z"),
    ...patch,
  } satisfies IdleInstruction;
}

let stored: IdleInstruction | null;
let putBodies: Record<string, unknown>[];
let pauseCalls: number;
let resumeCalls: number;
let deleteCalls: number;

beforeEach(() => {
  toastMock.mockReset();
  stored = null;
  putBodies = [];
  pauseCalls = 0;
  resumeCalls = 0;
  deleteCalls = 0;
  server.use(
    getGetHomeDashboardMockHandler(
      getGetHomeDashboardResponseMock200({ attention: [] }),
    ),
    getGetExpertMockHandler(() => maria),
    getGetV1ListExecutionSchedulesForAUserMockHandler([]),
    getListExpertRunsMockHandler([]),
    getGetExpertActivityMockHandler({ timezone: "UTC", days: [] }),
    getGetExpertIdleInstructionMockHandler(() => stored as never),
    getSetExpertIdleInstructionMockHandler(async ({ request }) => {
      const body = (await request.clone().json()) as Record<string, unknown>;
      putBodies.push(body);
      stored = makeInstruction({
        prompt: (body.prompt as string | null) ?? null,
        workflow_id: (body.workflow_id as string | null) ?? null,
        idle_minutes: body.idle_minutes as number,
        cooldown_minutes: (body.cooldown_minutes as number | null) ?? null,
        count_automation_activity: body.count_automation_activity as boolean,
        active_days: body.active_days as number[],
        active_start_minute:
          (body.active_start_minute as number | null) ?? null,
        active_end_minute: (body.active_end_minute as number | null) ?? null,
        active_timezone: (body.active_timezone as string | null) ?? null,
        updated_at: new Date("2026-12-02T00:00:00Z"),
      });
      return stored;
    }),
    getPauseExpertIdleInstructionMockHandler(() => {
      pauseCalls += 1;
      stored = makeInstruction({
        ...stored,
        paused: true,
        updated_at: new Date("2026-12-03T00:00:00Z"),
      });
      return stored;
    }),
    getResumeExpertIdleInstructionMockHandler(() => {
      resumeCalls += 1;
      stored = makeInstruction({
        ...stored,
        paused: false,
        updated_at: new Date("2026-12-04T00:00:00Z"),
      });
      return stored;
    }),
    getDeleteExpertIdleInstructionMockHandler(() => {
      deleteCalls += 1;
      stored = null;
    }),
  );
});

afterEach(() => {
  window.localStorage.removeItem("team-workflows-view");
});

async function openSettings() {
  const user = userEvent.setup();
  await user.click(await screen.findByRole("tab", { name: "Settings" }));
  const section = await screen.findByRole("region", {
    name: "Maria idle instructions",
  });
  // The form stays disabled until the saved instructions have loaded.
  await waitFor(() =>
    expect(
      (screen.getByLabelText("Prompt") as HTMLTextAreaElement).disabled,
    ).toBe(false),
  );
  return { user, section };
}

function pick(label: string, option: string) {
  fireEvent.click(screen.getByRole("combobox", { name: label }));
  // By text: a role query over every timezone takes seconds.
  fireEvent.click(screen.getByText(option, { selector: "[role=option] *" }));
}

describe("Expert idle instructions", () => {
  test("starts empty and cannot be saved without a prompt or workflow", async () => {
    render(<ExpertDetailPage />);
    await openSettings();

    expect(
      (screen.getByRole("button", { name: "Save" }) as HTMLButtonElement)
        .disabled,
    ).toBe(true);
    expect(screen.queryByRole("button", { name: "Pause" })).toBeNull();
    expect(screen.queryByRole("button", { name: "Remove" })).toBeNull();
  });

  test("saves a prompt with an idle time and a cooldown", async () => {
    render(<ExpertDetailPage />);
    const { user } = await openSettings();

    await user.type(
      screen.getByLabelText("Prompt"),
      "  Summarise what changed.  ",
    );
    const idle = screen.getByLabelText("Idle for (minutes)");
    await user.clear(idle);
    await user.type(idle, "30");
    await user.type(
      screen.getByLabelText("Cooldown (minutes, optional)"),
      "120",
    );
    await user.click(screen.getByRole("button", { name: "Save" }));

    await waitFor(() =>
      expect(putBodies).toEqual([
        {
          prompt: "Summarise what changed.",
          workflow_id: null,
          idle_minutes: 30,
          cooldown_minutes: 120,
          count_automation_activity: false,
          use_connected_services: false,
          active_days: [],
          active_start_minute: null,
          active_end_minute: null,
          active_timezone: null,
        },
      ]),
    );
    await waitFor(() =>
      expect(toastMock).toHaveBeenCalledWith({
        title: "Idle instructions saved",
      }),
    );
    expect(await screen.findByRole("button", { name: "Pause" })).toBeTruthy();
  });

  test("can run an installed workflow with no cooldown", async () => {
    render(<ExpertDetailPage />);
    const { user } = await openSettings();

    pick("Workflow to run", "Weekly report");
    // A run needs the owner's permission to start a workflow.
    expect(screen.getByRole("button", { name: "Save" })).toHaveProperty(
      "disabled",
      true,
    );
    expect(screen.getByText(/Turn this on to run a workflow/)).toBeTruthy();
    await user.click(screen.getByLabelText("Use my connected services"));
    await user.click(screen.getByRole("button", { name: "Save" }));

    await waitFor(() =>
      expect(putBodies).toEqual([
        {
          prompt: null,
          workflow_id: "wf-weekly",
          idle_minutes: 60,
          cooldown_minutes: null,
          count_automation_activity: false,
          use_connected_services: true,
          active_days: [],
          active_start_minute: null,
          active_end_minute: null,
          active_timezone: null,
        },
      ]),
    );
  });

  test("saves active hours in the chosen timezone and counts routine chats", async () => {
    render(<ExpertDetailPage />);
    const { user } = await openSettings();

    await user.type(screen.getByLabelText("Prompt"), "Check in.");
    await user.click(screen.getByLabelText("Mon"));
    await user.click(screen.getByLabelText("Fri"));
    await user.click(screen.getByLabelText("Mon")); // off again
    fireEvent.change(screen.getByLabelText("From"), {
      target: { value: "09:00" },
    });
    fireEvent.change(screen.getByLabelText("Until"), {
      target: { value: "17:30" },
    });
    pick("Timezone", "America/New_York");
    await user.click(
      screen.getByLabelText(/Count routines and scheduled chats as activity/),
    );
    await user.click(screen.getByRole("button", { name: "Save" }));

    await waitFor(() =>
      expect(putBodies).toEqual([
        {
          prompt: "Check in.",
          workflow_id: null,
          idle_minutes: 60,
          cooldown_minutes: null,
          count_automation_activity: true,
          use_connected_services: false,
          active_days: [4],
          active_start_minute: 540,
          active_end_minute: 1050,
          active_timezone: "America/New_York",
        },
      ]),
    );
  });

  test("removes the instruction only once confirmed", async () => {
    stored = makeInstruction();
    render(<ExpertDetailPage />);
    const { user } = await openSettings();

    await user.click(await screen.findByRole("button", { name: "Remove" }));
    await user.click(screen.getByRole("button", { name: "Cancel" }));
    expect(deleteCalls).toBe(0);

    await user.click(screen.getByRole("button", { name: "Remove" }));
    await user.click(
      screen.getByRole("button", { name: "Remove idle instructions" }),
    );

    await waitFor(() => expect(deleteCalls).toBe(1));
  });

  test("needs both a start and an end time", async () => {
    render(<ExpertDetailPage />);
    const { user } = await openSettings();

    await user.type(screen.getByLabelText("Prompt"), "Check in.");
    fireEvent.change(screen.getByLabelText("From"), {
      target: { value: "09:00" },
    });

    expect(await screen.findByText(/Set both a start and an end/)).toBeTruthy();
    expect(
      (screen.getByRole("button", { name: "Save" }) as HTMLButtonElement)
        .disabled,
    ).toBe(true);
  });

  test("shows the saved active hours", async () => {
    stored = makeInstruction({
      count_automation_activity: true,
      active_days: [0, 1],
      active_start_minute: 22 * 60,
      active_end_minute: 6 * 60,
      active_timezone: "Europe/London",
    });
    render(<ExpertDetailPage />);
    await openSettings();

    await waitFor(() =>
      expect((screen.getByLabelText("From") as HTMLInputElement).value).toBe(
        "22:00",
      ),
    );
    expect((screen.getByLabelText("Until") as HTMLInputElement).value).toBe(
      "06:00",
    );
    expect(
      screen.getByRole("combobox", { name: "Timezone" }).textContent,
    ).toContain("Europe/London");
    expect(
      screen.getByRole("checkbox", { name: "Mon", checked: true }),
    ).toBeTruthy();
    expect(
      screen.getByRole("checkbox", { name: "Wed", checked: false }),
    ).toBeTruthy();
  });

  test("refuses a cooldown the server would refuse", async () => {
    render(<ExpertDetailPage />);
    const { user } = await openSettings();

    await user.type(screen.getByLabelText("Prompt"), "Check in.");
    await user.type(screen.getByLabelText("Cooldown (minutes, optional)"), "3");

    expect(await screen.findByText(/Enter 5 to 43200 minutes/)).toBeTruthy();
    expect(
      (screen.getByRole("button", { name: "Save" }) as HTMLButtonElement)
        .disabled,
    ).toBe(true);
  });

  test("refuses an idle time that is too short", async () => {
    render(<ExpertDetailPage />);
    const { user } = await openSettings();

    await user.type(screen.getByLabelText("Prompt"), "Check in.");
    const idle = screen.getByLabelText("Idle for (minutes)");
    await user.clear(idle);
    await user.type(idle, "2");

    expect(await screen.findByText(/Enter 5 to 10080 minutes/)).toBeTruthy();
    expect(
      (screen.getByRole("button", { name: "Save" }) as HTMLButtonElement)
        .disabled,
    ).toBe(true);
  });

  test("shows what is saved, when it last ran and the chat it ran in", async () => {
    stored = makeInstruction({
      last_run_at: new Date(Date.now() - 2 * 60 * 60 * 1000),
      last_run_session_id: "session-9",
      last_skip_reason: "The expert was busy.",
    });
    render(<ExpertDetailPage />);
    const { section } = await openSettings();

    await waitFor(() =>
      expect(
        (screen.getByLabelText("Prompt") as HTMLTextAreaElement).value,
      ).toBe("Tidy the backlog."),
    );
    expect(
      (screen.getByLabelText("Idle for (minutes)") as HTMLInputElement).value,
    ).toBe("90");
    expect(
      (
        screen.getByLabelText(
          "Cooldown (minutes, optional)",
        ) as HTMLInputElement
      ).value,
    ).toBe("240");
    expect(section.textContent).toContain("Last ran");
    expect(section.textContent).toContain("Last skipped: The expert was busy.");
    expect(
      screen
        .getByRole("link", { name: "See what it did" })
        .getAttribute("href"),
    ).toBe("/copilot?sessionId=session-9");
  });

  test("pauses, resumes and removes", async () => {
    stored = makeInstruction();
    render(<ExpertDetailPage />);
    const { user, section } = await openSettings();

    await user.click(await screen.findByRole("button", { name: "Pause" }));
    await waitFor(() => expect(pauseCalls).toBe(1));
    expect(await screen.findByRole("button", { name: "Resume" })).toBeTruthy();
    expect(section.textContent).toContain("Paused.");

    await user.click(screen.getByRole("button", { name: "Resume" }));
    await waitFor(() => expect(resumeCalls).toBe(1));
    expect(await screen.findByRole("button", { name: "Pause" })).toBeTruthy();

    await user.click(screen.getByRole("button", { name: "Remove" }));
    await user.click(
      screen.getByRole("button", { name: "Remove idle instructions" }),
    );
    await waitFor(() => expect(deleteCalls).toBe(1));
    await waitFor(() =>
      expect(screen.queryByRole("button", { name: "Remove" })).toBeNull(),
    );
    await waitFor(() =>
      expect(
        (screen.getByLabelText("Prompt") as HTMLTextAreaElement).value,
      ).toBe(""),
    );
  });

  test("keeps unsaved edits when the instruction is paused", async () => {
    stored = makeInstruction();
    render(<ExpertDetailPage />);
    const { user } = await openSettings();
    const prompt = screen.getByLabelText("Prompt") as HTMLTextAreaElement;
    await user.clear(prompt);
    await user.type(prompt, "Draft the report.");

    await user.click(await screen.findByRole("button", { name: "Pause" }));
    expect(await screen.findByRole("button", { name: "Resume" })).toBeTruthy();

    expect(prompt.value).toBe("Draft the report.");
  });

  test("will not save over instructions it failed to load, and retries", async () => {
    stored = makeInstruction({ prompt: "Existing prompt" });
    let failing = true;
    server.use(
      http.get("*/api/proxy/api/experts/:expertId/idle-instruction", () =>
        failing
          ? HttpResponse.json({ detail: "boom" }, { status: 500 })
          : HttpResponse.json(stored),
      ),
    );
    render(<ExpertDetailPage />);
    const user = userEvent.setup();
    await user.click(await screen.findByRole("tab", { name: "Settings" }));

    expect(
      await screen.findByText(/Could not load the saved idle instructions/),
    ).toBeTruthy();
    expect(
      (screen.getByRole("button", { name: "Save" }) as HTMLButtonElement)
        .disabled,
    ).toBe(true);
    expect(putBodies).toHaveLength(0);

    failing = false;
    await user.click(screen.getByRole("button", { name: "Try Again" }));
    await waitFor(() =>
      expect(
        (screen.getByLabelText("Prompt") as HTMLTextAreaElement).value,
      ).toBe("Existing prompt"),
    );
    expect(
      screen.queryByText(/Could not load the saved idle instructions/),
    ).toBeNull();
  });
});
