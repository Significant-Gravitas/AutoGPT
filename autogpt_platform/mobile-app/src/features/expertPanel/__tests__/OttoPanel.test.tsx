import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react-native";

import { ApiError, apiRequest } from "@/lib/api/client";
import type { Routine } from "@/lib/api/routines";

import { OttoPanel } from "../components/OttoPanel";

jest.mock("expo-router", () => ({ router: { push: jest.fn() } }));
jest.mock("react-native-safe-area-context", () => ({
  useSafeAreaInsets: () => ({ top: 0, bottom: 0 }),
}));
jest.mock("react-native-keyboard-controller", () => ({
  KeyboardAvoidingView: ({ children }: React.PropsWithChildren) => children,
}));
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
jest.mock("@/features/share/components/ShareChatButton", () => ({ ShareChatButton: () => null }));
jest.mock("@/features/files/components/FileViewer", () => ({ FileViewer: () => null }));
jest.mock("@/features/connections/components/AddConnectionSheet/AddConnectionSheet", () => {
  const { Text } = jest.requireActual<typeof import("react-native")>("react-native");
  return {
    AddConnectionSheet: ({ isOpen }: { isOpen: boolean }) =>
      isOpen ? <Text>Pick a service</Text> : null,
  };
});
jest.mock("@/lib/session", () => ({ sessionGeneration: () => 1 }));
// The server, by path, so the test sees which routes Otto's panel uses.
jest.mock("@/lib/api/client", () => ({
  ...jest.requireActual("@/lib/api/client"),
  apiRequest: jest.fn(),
}));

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

const github = {
  id: "github-1",
  provider: "github",
  type: "oauth2",
  title: "Work account",
  username: "mina-dev",
};

let client: QueryClient;

function serve(listRoutines: () => Promise<Routine[]>, credentials: object[] = []) {
  jest.mocked(apiRequest).mockImplementation((path: string) => {
    if (path === "/api/routines") return listRoutines();
    if (path === "/api/routines/digest/disable") {
      return Promise.resolve({ ...digest, enabled: false });
    }
    if (path === "/api/integrations/credentials") return Promise.resolve(credentials);
    if (path === "/api/workspace/files") return Promise.resolve({ files: [], has_more: false });
    if (path.includes("timezone")) return Promise.resolve({ timezone: "UTC" });
    return Promise.resolve([]);
  });
}

async function renderPanel() {
  const onCompose = jest.fn();
  client = new QueryClient({
    defaultOptions: { queries: { retry: false, gcTime: Infinity }, mutations: { gcTime: Infinity } },
  });
  await render(
    <QueryClientProvider client={client}>
      <OttoPanel sessionID="chat-1" isOpen onClose={jest.fn()} onCompose={onCompose} />
    </QueryClientProvider>,
  );
  return { onCompose };
}

afterEach(async () => {
  await cleanup();
  client.clear();
  jest.clearAllMocks();
});

it("shows who Otto is, with the same tabs as an expert's panel", async () => {
  serve(() => Promise.resolve([digest]));
  await renderPanel();

  expect(await screen.findByRole("header", { name: "Otto" })).toBeTruthy();
  expect(screen.getByText("Head of AI")).toBeTruthy();
  expect(screen.getByRole("tab", { name: "Activity" })).toBeSelected();
  expect(screen.queryByRole("button", { name: /^Manage/ })).toBeNull();

  await fireEvent.press(screen.getByRole("tab", { name: "Library" }));
  expect(await screen.findByText("No files yet")).toBeTruthy();
  expect(screen.queryByText("Morning digest")).toBeNull();
});

it("lists what Otto can use and adds a connection", async () => {
  serve(() => Promise.resolve([]), [github]);
  await renderPanel();

  await fireEvent.press(screen.getByRole("tab", { name: "Connections" }));
  expect(await screen.findByText("Otto can use")).toBeTruthy();
  expect(await screen.findByText("GitHub")).toBeTruthy();
  expect(screen.getByText("Work account")).toBeTruthy();
  expect(screen.queryByRole("button", { name: /^Remove/ })).toBeNull();

  await fireEvent.press(screen.getByRole("button", { name: "Add connection" }));
  expect(await screen.findByText("Pick a service")).toBeTruthy();
});

it("offers the first connection when there are none", async () => {
  serve(() => Promise.resolve([]));
  await renderPanel();

  await fireEvent.press(screen.getByRole("tab", { name: "Connections" }));
  expect(await screen.findByText("Connect a service and Otto can use it for you.")).toBeTruthy();
  await fireEvent.press(screen.getByRole("button", { name: "Add connection" }));

  expect(await screen.findByText("Pick a service")).toBeTruthy();
});

it("lists Otto's routines, switches one off and shows its runs", async () => {
  serve(() => Promise.resolve([digest]));
  await renderPanel();

  await fireEvent.press(await screen.findByRole("switch", { name: "Morning digest" }));
  await waitFor(() =>
    expect(apiRequest).toHaveBeenCalledWith("/api/routines/digest/disable", { method: "POST" }),
  );

  await fireEvent.press(screen.getByText("Morning digest"));
  expect(await screen.findByText("No runs yet.")).toBeTruthy();
  expect(apiRequest).toHaveBeenCalledWith("/api/routines/digest/runs");
});

it("offers to add the first one in the chat's composer", async () => {
  serve(() => Promise.resolve([]));
  const { onCompose } = await renderPanel();

  expect(await screen.findByText("Give Otto work to do on a schedule and it shows up here.")).toBeTruthy();
  await fireEvent.press(screen.getByRole("button", { name: "Add routine" }));

  expect(onCompose).toHaveBeenCalledWith("Set up a routine to ");
});

it("says so on a server that has no routines for Otto", async () => {
  serve(() => Promise.reject(new ApiError(404, "Not Found")));
  await renderPanel();

  expect(await screen.findByText("Routines for Otto aren't available yet.")).toBeTruthy();
  expect(screen.queryByRole("button", { name: "Add routine" })).toBeNull();
  expect(screen.queryByText("Couldn't load your routines.")).toBeNull();
});

it("offers to try again when they don't load", async () => {
  serve(() => Promise.reject(new ApiError(500, "Server error")));
  await renderPanel();

  expect(await screen.findByText("Couldn't load your routines.")).toBeTruthy();
  serve(() => Promise.resolve([digest]));
  await fireEvent.press(screen.getByRole("button", { name: "Try again" }));

  expect(await screen.findByText("Morning digest")).toBeTruthy();
});
