import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react-native";

import { ApiError, apiRequest } from "@/lib/api/client";
import type { Routine } from "@/lib/api/routines";

import { OttoRoutines } from "../components/OttoRoutines";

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
jest.mock("@/lib/session", () => ({ sessionGeneration: () => 1 }));
// The server, by path, so the test sees which routes Otto's routines use.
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

let client: QueryClient;

function serve(listRoutines: () => Promise<Routine[]>) {
  jest.mocked(apiRequest).mockImplementation((path: string) => {
    if (path === "/api/routines") return listRoutines();
    if (path === "/api/routines/digest/disable") {
      return Promise.resolve({ ...digest, enabled: false });
    }
    if (path.includes("timezone")) return Promise.resolve({ timezone: "UTC" });
    return Promise.resolve([]);
  });
}

async function renderRoutines() {
  const onCompose = jest.fn();
  client = new QueryClient({
    defaultOptions: { queries: { retry: false, gcTime: Infinity }, mutations: { gcTime: Infinity } },
  });
  await render(
    <QueryClientProvider client={client}>
      <OttoRoutines isOpen onCompose={onCompose} />
    </QueryClientProvider>,
  );
  return { onCompose };
}

afterEach(async () => {
  await cleanup();
  client.clear();
  jest.clearAllMocks();
});

it("lists Otto's routines, switches one off and shows its runs", async () => {
  serve(() => Promise.resolve([digest]));
  await renderRoutines();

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
  const { onCompose } = await renderRoutines();

  expect(await screen.findByText("Give Otto work to do on a schedule.")).toBeTruthy();
  await fireEvent.press(screen.getByRole("button", { name: "Add routine" }));

  expect(onCompose).toHaveBeenCalledWith("Set up a routine to ");
});

it("stays hidden on a server that has no route for them", async () => {
  serve(() => Promise.reject(new ApiError(404, "Not Found")));
  await renderRoutines();

  await waitFor(() => expect(screen.queryByText("Routines")).toBeNull());
  expect(screen.queryByText("Couldn't load your routines.")).toBeNull();
});

it("offers to try again when they don't load", async () => {
  serve(() => Promise.reject(new ApiError(500, "Server error")));
  await renderRoutines();

  expect(await screen.findByText("Couldn't load your routines.")).toBeTruthy();
  serve(() => Promise.resolve([digest]));
  await fireEvent.press(screen.getByRole("button", { name: "Try again" }));

  expect(await screen.findByText("Morning digest")).toBeTruthy();
});
