import * as Notifications from "expo-notifications";

import { endTaskActivities } from "@/features/taskActivity/taskActivity";
import { readDraft, saveDraft } from "@/features/chat/drafts";
import { homeDraftFor, setHomeDraft } from "@/features/home/homeDraft";
import { endSession } from "@/lib/auth/nativeSession";
import { signOut } from "@/lib/session";

jest.mock("expo-notifications", () => ({
  dismissAllNotificationsAsync: jest.fn(async () => undefined),
  setBadgeCountAsync: jest.fn(async () => true),
}));
jest.mock("@/lib/auth/nativeSession", () => ({
  confirmSession: jest.fn(),
  endSession: jest.fn(async () => undefined),
}));
jest.mock("@/features/taskActivity/taskActivity", () => ({ endTaskActivities: jest.fn() }));
jest.mock("@/lib/auth/token", () => ({ clearAccessToken: jest.fn() }));
jest.mock("@/lib/analytics/client", () => ({ resetAnalytics: jest.fn() }));
jest.mock("@/lib/sharedFiles", () => ({ clearSharedFiles: jest.fn() }));
jest.mock("@/lib/queryPersist", () => ({
  PERSIST_MAX_AGE_MS: 1000,
  queryPersister: { removeClient: jest.fn(async () => undefined) },
}));

const mockStored = new Map<string, string>();
jest.mock("expo-sqlite/kv-store", () => ({
  __esModule: true,
  default: {
    getItemSync: (key: string) => mockStored.get(key) ?? null,
    setItemSync: (key: string, value: string) => mockStored.set(key, value),
    removeItemSync: (key: string) => mockStored.delete(key),
  },
}));

const notifications = jest.mocked(Notifications);

afterEach(() => {
  jest.clearAllMocks();
});

it("clears the last account's notifications and badge on sign-out", async () => {
  await signOut();

  expect(notifications.dismissAllNotificationsAsync).toHaveBeenCalledTimes(1);
  expect(notifications.setBadgeCountAsync).toHaveBeenCalledWith(0);
  expect(endSession).toHaveBeenCalledTimes(1);
});

it("takes the last account's tasks off the lock screen on sign-out", async () => {
  await signOut();

  expect(endTaskActivities).toHaveBeenCalledTimes(1);
});

it("signs out even when the notifications can't be cleared", async () => {
  notifications.dismissAllNotificationsAsync.mockRejectedValueOnce(new Error("no module"));
  notifications.setBadgeCountAsync.mockRejectedValueOnce(new Error("no module"));

  await expect(signOut()).resolves.toBeUndefined();

  expect(endSession).toHaveBeenCalledTimes(1);
});

it("does not wait for the notifications to clear", async () => {
  notifications.dismissAllNotificationsAsync.mockReturnValueOnce(new Promise(() => {}));

  await expect(signOut()).resolves.toBeUndefined();
});

it("forgets every chat's draft on sign-out, on the phone too", async () => {
  saveDraft("chat-1", "Half a thought");
  mockStored.set("autogpt.chatDrafts", JSON.stringify({ "chat-2": "Saved earlier" }));

  await signOut();

  expect(readDraft("chat-1")).toBe("");
  expect(readDraft("chat-2")).toBe("");
  expect(mockStored.has("autogpt.chatDrafts")).toBe(false);
});

it("keeps a share's Home draft apart from chat drafts, and forgets both on sign-out", async () => {
  setHomeDraft("share-1", { text: "From the share sheet", files: [] });
  saveDraft("chat-1", "Half a thought");

  expect(homeDraftFor("share-1")?.text).toBe("From the share sheet");
  expect(readDraft("chat-1")).toBe("Half a thought");

  await signOut();

  expect(homeDraftFor("share-1")).toBeNull();
  expect(readDraft("chat-1")).toBe("");
});
