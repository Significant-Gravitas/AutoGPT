import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react-native";

import { ApiError } from "@/lib/api/client";
import {
  expertNotificationKeys,
  getExpertNotifications,
  setExpertNotifications,
  type ExpertNotificationSettings,
} from "@/lib/api/expertNotifications";

import { NotificationsRow } from "../components/NotificationsRow";

jest.mock("@/lib/api/expertNotifications", () => ({
  ...jest.requireActual("@/lib/api/expertNotifications"),
  getExpertNotifications: jest.fn(),
  setExpertNotifications: jest.fn(),
}));

const LABEL = "Get notified when Mina finishes or is waiting for you.";
let client: QueryClient;

async function renderRow() {
  client = new QueryClient({
    defaultOptions: { queries: { retry: false, gcTime: Infinity }, mutations: { gcTime: Infinity } },
  });
  await render(
    <QueryClientProvider client={client}>
      <NotificationsRow expertID="expert-1" expertName="Mina" isOpen />
    </QueryClientProvider>,
  );
}

afterEach(async () => {
  await cleanup();
  client?.clear();
  jest.clearAllMocks();
});

test("turning the switch off stops this expert's notifications", async () => {
  jest.mocked(getExpertNotifications).mockResolvedValue({ enabled: true });
  jest.mocked(setExpertNotifications).mockResolvedValue({ enabled: false });
  await renderRow();

  const toggle = await screen.findByRole("switch", { name: LABEL });
  expect(toggle).toBeChecked();

  await fireEvent.press(toggle);

  expect(setExpertNotifications).toHaveBeenCalledWith("expert-1", false);
  await waitFor(() => expect(screen.getByRole("switch", { name: LABEL })).not.toBeChecked());
});

test("a load already on its way when the switch moves can't put it back", async () => {
  jest.mocked(getExpertNotifications).mockResolvedValueOnce({ enabled: true });
  jest.mocked(setExpertNotifications).mockResolvedValue({ enabled: false });
  await renderRow();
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

test("a switch the server refuses goes back and says so", async () => {
  jest.mocked(getExpertNotifications).mockResolvedValue({ enabled: false });
  jest.mocked(setExpertNotifications).mockRejectedValue(new ApiError(500, "down"));
  await renderRow();

  await fireEvent.press(await screen.findByRole("switch", { name: LABEL }));

  expect(await screen.findByText("Couldn't change this. Try again.")).toBeOnTheScreen();
  expect(screen.getByRole("switch", { name: LABEL })).not.toBeChecked();
});

test("a server without the switch shows no row", async () => {
  jest.mocked(getExpertNotifications).mockRejectedValue(new ApiError(404, "Not Found"));
  await renderRow();

  await waitFor(() => expect(getExpertNotifications).toHaveBeenCalled());
  expect(screen.queryByRole("switch")).toBeNull();
});
