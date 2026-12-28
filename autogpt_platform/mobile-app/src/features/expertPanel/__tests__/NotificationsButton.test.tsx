import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react-native";

import { ApiError } from "@/lib/api/client";
import {
  expertNotificationKeys,
  getExpertNotifications,
  setExpertNotifications,
  type ExpertNotificationSettings,
} from "@/lib/api/expertNotifications";

import { NotificationsButton } from "../components/NotificationsButton";

jest.mock("@/lib/api/expertNotifications", () => ({
  ...jest.requireActual("@/lib/api/expertNotifications"),
  getExpertNotifications: jest.fn(),
  setExpertNotifications: jest.fn(),
}));

const LABEL = "Notifications from Mina";
let client: QueryClient;

async function renderBell() {
  const onToast = jest.fn();
  client = new QueryClient({
    defaultOptions: { queries: { retry: false, gcTime: Infinity }, mutations: { gcTime: Infinity } },
  });
  await render(
    <QueryClientProvider client={client}>
      <NotificationsButton expertID="expert-1" expertName="Mina" isOpen onToast={onToast} />
    </QueryClientProvider>,
  );
  return { onToast };
}

afterEach(async () => {
  await cleanup();
  client?.clear();
  jest.clearAllMocks();
});

test("a tap on the bell stops this expert's notifications and says so", async () => {
  jest.mocked(getExpertNotifications).mockResolvedValue({ enabled: true });
  jest.mocked(setExpertNotifications).mockResolvedValue({ enabled: false });
  const { onToast } = await renderBell();

  const toggle = await screen.findByRole("switch", { name: LABEL });
  expect(toggle).toBeChecked();

  await fireEvent.press(toggle);

  expect(setExpertNotifications).toHaveBeenCalledWith("expert-1", false);
  await waitFor(() => expect(screen.getByRole("switch", { name: LABEL })).not.toBeChecked());
  expect(onToast).toHaveBeenCalledWith({
    message: "Notifications from Mina are off.",
    tone: "success",
  });
});

test("a tap on a silenced bell brings them back and says what you'll hear", async () => {
  jest.mocked(getExpertNotifications).mockResolvedValue({ enabled: false });
  jest.mocked(setExpertNotifications).mockResolvedValue({ enabled: true });
  const { onToast } = await renderBell();

  await fireEvent.press(await screen.findByRole("switch", { name: LABEL }));

  expect(setExpertNotifications).toHaveBeenCalledWith("expert-1", true);
  await waitFor(() =>
    expect(onToast).toHaveBeenCalledWith({
      message: "You'll hear when Mina finishes or needs you.",
      tone: "success",
    }),
  );
});

test("a load already on its way when the bell is tapped can't put it back", async () => {
  jest.mocked(getExpertNotifications).mockResolvedValueOnce({ enabled: true });
  jest.mocked(setExpertNotifications).mockResolvedValue({ enabled: false });
  await renderBell();
  const toggle = await screen.findByRole("switch", { name: LABEL });
  let finishLoad: (settings: ExpertNotificationSettings) => void = () => undefined;
  jest.mocked(getExpertNotifications).mockReturnValueOnce(
    new Promise((resolve) => {
      finishLoad = resolve;
    }),
  );
  await act(async () => {
    void client.refetchQueries({ queryKey: expertNotificationKeys.settings("expert-1") });
  });

  await fireEvent.press(toggle);
  await waitFor(() => expect(screen.getByRole("switch", { name: LABEL })).not.toBeChecked());
  await act(async () => {
    finishLoad({ enabled: true });
  });

  expect(screen.getByRole("switch", { name: LABEL })).not.toBeChecked();
});

test("a change the server refuses goes back and says so", async () => {
  jest.mocked(getExpertNotifications).mockResolvedValue({ enabled: false });
  jest.mocked(setExpertNotifications).mockRejectedValue(new ApiError(500, "down"));
  const { onToast } = await renderBell();

  await fireEvent.press(await screen.findByRole("switch", { name: LABEL }));

  await waitFor(() =>
    expect(onToast).toHaveBeenCalledWith({
      message: "Couldn't change notifications. Try again.",
      tone: "error",
    }),
  );
  expect(screen.getByRole("switch", { name: LABEL })).not.toBeChecked();
});

test("the bell waits for a change to be saved, and says nothing once its panel is gone", async () => {
  jest.mocked(getExpertNotifications).mockResolvedValue({ enabled: true });
  let save: (settings: ExpertNotificationSettings) => void = () => undefined;
  jest.mocked(setExpertNotifications).mockReturnValue(
    new Promise((resolve) => {
      save = resolve;
    }),
  );
  const { onToast } = await renderBell();

  await fireEvent.press(await screen.findByRole("switch", { name: LABEL }));
  await waitFor(() => expect(screen.getByRole("switch", { name: LABEL })).toBeDisabled());

  await cleanup();
  await act(async () => {
    save({ enabled: false });
  });

  expect(onToast).not.toHaveBeenCalled();
  expect(client.getQueryData(expertNotificationKeys.settings("expert-1"))).toEqual({
    enabled: false,
  });
});

test("a server without the setting shows no bell", async () => {
  jest.mocked(getExpertNotifications).mockRejectedValue(new ApiError(404, "Not Found"));
  await renderBell();

  await waitFor(() => expect(getExpertNotifications).toHaveBeenCalled());
  expect(screen.queryByRole("switch")).toBeNull();
});
