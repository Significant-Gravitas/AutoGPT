import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react-native";

import {
  getExpertComputer,
  getExpertDetail,
  listExpertRuns,
  listFollowupSchedules,
  listGraphSchedules,
} from "@/lib/api/expertActivity";
import {
  deleteRoutine,
  disableRoutine,
  enableRoutine,
  listRoutineRuns,
  listRoutines,
  type Routine,
} from "@/lib/api/routines";
import { getTimezone } from "@/lib/api/preferences";
import { listPausedScheduledChats } from "@/lib/api/scheduledChats";

import { ActivityTab } from "../components/ActivityTab";

jest.mock("expo-router", () => ({ router: { push: jest.fn() } }));
jest.mock("@/lib/session", () => ({ sessionGeneration: () => 1 }));
jest.mock("react-native-safe-area-context", () => ({
  useSafeAreaInsets: () => ({ top: 0, bottom: 0 }),
}));
jest.mock("react-native-keyboard-controller", () => ({
  KeyboardAvoidingView: ({ children }: React.PropsWithChildren) => children,
}));
// The swipe itself is the library's; the test presses the action it reveals.
jest.mock("react-native-gesture-handler/ReanimatedSwipeable", () => {
  const { View } = jest.requireActual<typeof import("react-native")>("react-native");
  return function Swipeable({
    children,
    renderRightActions,
  }: React.PropsWithChildren<{ renderRightActions: () => React.ReactNode }>) {
    return (
      <View>
        {children}
        {renderRightActions()}
      </View>
    );
  };
});
jest.mock("@/features/computer/components/ComputerViewer", () => ({
  ComputerViewer: () => null,
}));
jest.mock("@/lib/api/expertActivity", () => ({
  ...jest.requireActual("@/lib/api/expertActivity"),
  getExpertDetail: jest.fn(),
  listGraphSchedules: jest.fn(),
  listFollowupSchedules: jest.fn(),
  listExpertRuns: jest.fn(),
  getExpertComputer: jest.fn(),
}));
jest.mock("@/lib/api/routines", () => ({
  ...jest.requireActual("@/lib/api/routines"),
  listRoutines: jest.fn(),
  enableRoutine: jest.fn(),
  disableRoutine: jest.fn(),
  deleteRoutine: jest.fn(),
  listRoutineRuns: jest.fn(),
}));
jest.mock("@/lib/api/preferences", () => ({
  ...jest.requireActual("@/lib/api/preferences"),
  getTimezone: jest.fn(),
}));
jest.mock("@/lib/api/scheduledChats", () => ({
  ...jest.requireActual("@/lib/api/scheduledChats"),
  listPausedScheduledChats: jest.fn(),
}));

const EXPERT_ID = "expert-1";

const digest: Routine = {
  id: "digest",
  title: "Morning digest",
  prompt: "Summarise my inbox.",
  crons: ["0 9 * * 1-5"],
  run_at: null,
  asks: [],
  enabled: true,
  customized: true,
};
const report: Routine = {
  id: "report",
  title: "Weekly report",
  prompt: "Write the weekly report.",
  crons: ["0 17 * * 5"],
  run_at: null,
  asks: ["Which repo?"],
  enabled: false,
  customized: false,
};

let client: QueryClient;

async function renderTab() {
  const onCompose = jest.fn();
  client = new QueryClient({
    defaultOptions: { queries: { retry: false, gcTime: Infinity }, mutations: { gcTime: Infinity } },
  });
  await render(
    <QueryClientProvider client={client}>
      <ActivityTab expertID={EXPERT_ID} expertName="Mina" isOpen onCompose={onCompose} />
    </QueryClientProvider>,
  );
  return { onCompose };
}

beforeEach(() => {
  jest.mocked(getExpertDetail).mockResolvedValue({
    id: EXPERT_ID,
    name: "Mina",
    identity: "",
    voice_preferences: "",
    boundaries: "",
    weekly_budget: null,
    weekly_spend: 0,
    autopilot_mode: null,
    source_template_id: null,
    schedules_paused_at: null,
    workflows: [],
  });
  jest.mocked(listGraphSchedules).mockResolvedValue([]);
  jest.mocked(listFollowupSchedules).mockResolvedValue([
    {
      id: "job",
      name: "Morning digest",
      next_run_time: "",
      expert_id: EXPERT_ID,
      routine_id: "digest",
    },
  ]);
  jest.mocked(listExpertRuns).mockResolvedValue([]);
  jest.mocked(getExpertComputer).mockResolvedValue({
    e2b_active: false,
    box: null,
    screen_on: false,
  });
  jest.mocked(listPausedScheduledChats).mockResolvedValue([]);
  jest.mocked(listRoutines).mockResolvedValue([digest, report]);
  jest.mocked(getTimezone).mockResolvedValue({ timezone: "UTC" });
});

afterEach(async () => {
  await cleanup();
  client?.clear();
  jest.clearAllMocks();
});

test("each routine has a switch, and a routine's jobs stay out of Upcoming", async () => {
  await renderTab();

  expect(await screen.findByText("Morning digest")).toBeOnTheScreen();
  expect(screen.getByText("Weekly report")).toBeOnTheScreen();
  expect(screen.getByText("Off · needs a few answers")).toBeOnTheScreen();
  expect(screen.getByRole("switch", { name: "Morning digest" })).toBeChecked();
  expect(screen.getByRole("switch", { name: "Weekly report" })).not.toBeChecked();
  expect(screen.queryByText("Upcoming")).toBeNull();
});

// The routines as the server holds them, so a refetch after a switch reads what it changed.
function serveRoutines() {
  let stored = [digest, report];
  jest.mocked(listRoutines).mockImplementation(async () => stored);
  return function store(updated: Routine) {
    stored = stored.map((routine) => (routine.id === updated.id ? updated : routine));
    return updated;
  };
}

test("pausing and resuming a routine switches it off and on", async () => {
  const store = serveRoutines();
  jest.mocked(disableRoutine).mockImplementation(async () => store({ ...digest, enabled: false }));
  jest.mocked(enableRoutine).mockImplementation(async () => store(digest));
  await renderTab();

  await fireEvent.press(await screen.findByRole("switch", { name: "Morning digest" }));
  await waitFor(() => expect(disableRoutine).toHaveBeenCalledWith(EXPERT_ID, "digest"));
  await waitFor(() =>
    expect(screen.getByRole("switch", { name: "Morning digest" })).not.toBeChecked(),
  );

  await fireEvent.press(screen.getByRole("switch", { name: "Morning digest" }));
  await waitFor(() => expect(enableRoutine).toHaveBeenCalledWith(EXPERT_ID, "digest"));
  await waitFor(() =>
    expect(screen.getByRole("switch", { name: "Morning digest" })).toBeChecked(),
  );
});

test("quick off-then-on sends the requests in order and ends on", async () => {
  const store = serveRoutines();
  let finishDisable: () => void = () => {};
  jest.mocked(disableRoutine).mockReturnValue(
    new Promise((resolve) => {
      finishDisable = () => resolve(store({ ...digest, enabled: false }));
    }),
  );
  jest.mocked(enableRoutine).mockImplementation(async () => store(digest));
  await renderTab();

  await fireEvent.press(await screen.findByRole("switch", { name: "Morning digest" }));
  await waitFor(() => expect(disableRoutine).toHaveBeenCalledTimes(1));
  await waitFor(() =>
    expect(screen.getByRole("switch", { name: "Morning digest" })).not.toBeChecked(),
  );
  await fireEvent.press(screen.getByRole("switch", { name: "Morning digest" }));

  await waitFor(() =>
    expect(screen.getByRole("switch", { name: "Morning digest" })).toBeChecked(),
  );
  expect(enableRoutine).not.toHaveBeenCalled();

  finishDisable();

  await waitFor(() => expect(enableRoutine).toHaveBeenCalledWith(EXPERT_ID, "digest"));
  await waitFor(() => expect(listRoutines).toHaveBeenCalledTimes(2));
  expect(screen.getByRole("switch", { name: "Morning digest" })).toBeChecked();
});

test("an earlier tap's reply doesn't flip the switch back while a later one waits", async () => {
  const store = serveRoutines();
  let finishDisable: () => void = () => {};
  let finishEnable: () => void = () => {};
  jest.mocked(disableRoutine).mockReturnValue(
    new Promise((resolve) => {
      finishDisable = () => resolve(store({ ...digest, enabled: false }));
    }),
  );
  jest.mocked(enableRoutine).mockReturnValue(
    new Promise((resolve) => {
      finishEnable = () => resolve(store(digest));
    }),
  );
  await renderTab();

  await fireEvent.press(await screen.findByRole("switch", { name: "Morning digest" }));
  await waitFor(() =>
    expect(screen.getByRole("switch", { name: "Morning digest" })).not.toBeChecked(),
  );
  await fireEvent.press(screen.getByRole("switch", { name: "Morning digest" }));
  await waitFor(() =>
    expect(screen.getByRole("switch", { name: "Morning digest" })).toBeChecked(),
  );

  finishDisable();
  await waitFor(() => expect(enableRoutine).toHaveBeenCalledTimes(1));
  expect(screen.getByRole("switch", { name: "Morning digest" })).toBeChecked();

  finishEnable();
  await waitFor(() => expect(listRoutines).toHaveBeenCalledTimes(2));
  expect(screen.getByRole("switch", { name: "Morning digest" })).toBeChecked();
});

test("when both queued taps fail, the switch goes back to what the server holds", async () => {
  let failDisable: () => void = () => {};
  let failEnable: () => void = () => {};
  jest.mocked(disableRoutine).mockReturnValue(
    new Promise((_resolve, reject) => {
      failDisable = () => reject(new Error("down"));
    }),
  );
  jest.mocked(enableRoutine).mockReturnValue(
    new Promise((_resolve, reject) => {
      failEnable = () => reject(new Error("down"));
    }),
  );
  await renderTab();
  // The readback fails too, so only the switch's own rollback can set it right.
  jest.mocked(listRoutines).mockRejectedValue(new Error("down"));

  await fireEvent.press(await screen.findByRole("switch", { name: "Morning digest" }));
  await waitFor(() =>
    expect(screen.getByRole("switch", { name: "Morning digest" })).not.toBeChecked(),
  );
  await fireEvent.press(screen.getByRole("switch", { name: "Morning digest" }));
  await waitFor(() =>
    expect(screen.getByRole("switch", { name: "Morning digest" })).toBeChecked(),
  );

  await act(async () => failDisable());
  await waitFor(() => expect(enableRoutine).toHaveBeenCalledTimes(1));
  await act(async () => failEnable());

  expect(await screen.findByText("Couldn't change the routine. Try again.")).toBeOnTheScreen();
  expect(screen.getByRole("switch", { name: "Morning digest" })).toBeChecked();
});

test("a delete doesn't read the list back while a later tap still waits", async () => {
  let stored = [digest, report];
  jest.mocked(listRoutines).mockImplementation(async () => stored);
  let finishDelete: () => void = () => {};
  jest.mocked(deleteRoutine).mockReturnValue(
    new Promise((resolve) => {
      finishDelete = () => {
        stored = stored.filter((routine) => routine.id !== "report");
        resolve(undefined);
      };
    }),
  );
  let finishDisable: () => void = () => {};
  jest.mocked(disableRoutine).mockReturnValue(
    new Promise((resolve) => {
      finishDisable = () => {
        stored = stored.map((routine) =>
          routine.id === "digest" ? { ...routine, enabled: false } : routine,
        );
        resolve({ ...digest, enabled: false });
      };
    }),
  );
  await renderTab();

  await fireEvent.press(await screen.findByRole("button", { name: "Delete Weekly report" }));
  await waitFor(() => expect(deleteRoutine).toHaveBeenCalledTimes(1));
  await fireEvent.press(screen.getByRole("switch", { name: "Morning digest" }));
  await waitFor(() =>
    expect(screen.getByRole("switch", { name: "Morning digest" })).not.toBeChecked(),
  );

  await act(async () => finishDelete());
  await waitFor(() => expect(screen.queryByText("Weekly report")).toBeNull());
  await waitFor(() => expect(disableRoutine).toHaveBeenCalledTimes(1));
  expect(listRoutines).toHaveBeenCalledTimes(1);
  expect(screen.getByRole("switch", { name: "Morning digest" })).not.toBeChecked();

  await act(async () => finishDisable());
  await waitFor(() => expect(listRoutines).toHaveBeenCalledTimes(2));
  expect(screen.getByRole("switch", { name: "Morning digest" })).not.toBeChecked();
});

test("when the pause list won't load, the routines wait for it rather than read as on", async () => {
  jest.mocked(listPausedScheduledChats).mockRejectedValue(new Error("down"));
  await renderTab();

  expect(await screen.findByText("Some activity didn't load.")).toBeOnTheScreen();
  expect(screen.queryByRole("switch", { name: "Morning digest" })).toBeNull();

  jest.mocked(listPausedScheduledChats).mockResolvedValue([]);
  await fireEvent.press(screen.getByRole("button", { name: "Try again" }));

  expect(await screen.findByRole("switch", { name: "Morning digest" })).toBeChecked();
});

test("routines can't be opened until the pause list answers, and stay hidden if it fails", async () => {
  let failPaused: (error: Error) => void = () => {};
  jest.mocked(listPausedScheduledChats).mockReturnValue(
    new Promise((_resolve, reject) => {
      failPaused = reject;
    }),
  );
  await renderTab();

  expect(await screen.findByLabelText("Loading routines")).toBeOnTheScreen();
  await waitFor(() => expect(listRoutines).toHaveBeenCalled());
  expect(screen.queryByText("Morning digest")).toBeNull();

  await act(async () => failPaused(new Error("down")));

  expect(await screen.findByText("Some activity didn't load.")).toBeOnTheScreen();
  expect(screen.queryByText("Morning digest")).toBeNull();
  expect(screen.queryByRole("button", { name: "Edit" })).toBeNull();
});

test("a routine's times name the account's zone when the phone is elsewhere", async () => {
  jest.mocked(getTimezone).mockResolvedValue({ timezone: "Pacific/Chatham" });
  jest.mocked(listRoutineRuns).mockResolvedValue([]);
  await renderTab();

  await fireEvent.press(await screen.findByText("Morning digest"));

  expect(await screen.findByText(/Weekdays at 9:00.*\(Pacific\/Chatham\)$/)).toBeOnTheScreen();
});

test("a switch that fails goes back and says so", async () => {
  jest.mocked(disableRoutine).mockRejectedValue(new Error("down"));
  await renderTab();

  await fireEvent.press(await screen.findByRole("switch", { name: "Morning digest" }));

  expect(await screen.findByText("Couldn't change the routine. Try again.")).toBeOnTheScreen();
  expect(screen.getByRole("switch", { name: "Morning digest" })).toBeChecked();
});

test("switching on a proposal with open questions takes it to the chat", async () => {
  const { onCompose } = await renderTab();

  await fireEvent.press(await screen.findByRole("switch", { name: "Weekly report" }));

  expect(onCompose).toHaveBeenCalledWith("Switch on my “Weekly report” routine. ");
  expect(enableRoutine).not.toHaveBeenCalled();
});

test("swiping a routine away deletes it", async () => {
  jest.mocked(deleteRoutine).mockImplementation(async () => {
    jest.mocked(listRoutines).mockResolvedValue([report]);
  });
  await renderTab();

  await fireEvent.press(await screen.findByRole("button", { name: "Delete Morning digest" }));

  await waitFor(() => expect(deleteRoutine).toHaveBeenCalledWith(EXPERT_ID, "digest"));
  await waitFor(() => expect(screen.queryByText("Morning digest")).toBeNull());
});

test("Add routine opens the chat with the start of the request", async () => {
  const { onCompose } = await renderTab();

  await fireEvent.press(await screen.findByRole("button", { name: "Add routine" }));

  expect(onCompose).toHaveBeenCalledWith("Set up a routine to ");
});

test("an expert with other activity but no routines still offers Add routine", async () => {
  jest.mocked(listRoutines).mockResolvedValue([]);
  jest.mocked(listFollowupSchedules).mockResolvedValue([]);
  jest.mocked(listExpertRuns).mockResolvedValue([
    {
      execution_id: "run",
      agent_name: "Lead research",
      status: "completed",
      started_at: "2026-12-14T09:00:00Z",
      ended_at: "2026-12-14T09:02:00Z",
    },
  ]);
  const { onCompose } = await renderTab();

  expect(await screen.findByText("No routines yet")).toBeOnTheScreen();
  await fireEvent.press(screen.getByRole("button", { name: "Add routine" }));

  expect(onCompose).toHaveBeenCalledWith("Set up a routine to ");
});

test("a routine's details show its runs and why one failed, and Edit goes to chat", async () => {
  jest.mocked(listRoutineRuns).mockResolvedValue([
    {
      turn_id: "t3",
      status: "running",
      reason: null,
      session_id: "s",
      started_at: new Date().toISOString(),
      ended_at: null,
    },
    {
      turn_id: "t2",
      status: "failed",
      reason: "It couldn't use GitHub: the connection is missing or was refused.",
      session_id: "s",
      started_at: "2026-12-14T09:00:00Z",
      ended_at: "2026-12-14T09:02:00Z",
    },
    {
      turn_id: "t1",
      status: "succeeded",
      reason: null,
      session_id: "s",
      started_at: "2026-12-13T09:00:00Z",
      ended_at: "2026-12-13T09:01:00Z",
    },
  ]);
  const { onCompose } = await renderTab();

  await fireEvent.press(await screen.findByText("Morning digest"));

  expect(await screen.findByText("Running")).toBeOnTheScreen();
  expect(screen.getByText("Failed")).toBeOnTheScreen();
  expect(screen.getByText("Succeeded")).toBeOnTheScreen();
  expect(
    screen.getByText("It couldn't use GitHub: the connection is missing or was refused."),
  ).toBeOnTheScreen();
  expect(listRoutineRuns).toHaveBeenCalledWith(EXPERT_ID, "digest");

  await fireEvent.press(screen.getByRole("button", { name: "Edit routine" }));

  expect(onCompose).toHaveBeenCalledWith(
    expect.stringMatching(/^Change my “Morning digest” routine\. .*Summarise my inbox\.\n\nChange it to $/s),
  );
});
