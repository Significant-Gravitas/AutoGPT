import { Platform } from "react-native";
import { requestWidgetUpdate } from "react-native-android-widget";

import { loadAndroidSnapshot, saveWidgetSnapshot } from "../widgetStore";

const mockKeyStore = new Map<string, string>();
let mockDeleteFails = false;
let mockFinishDelete: () => void = () => undefined;
let mockHoldDelete = false;
let mockRefuseNextWrite = false;

jest.mock("@bacons/apple-targets", () => ({
  ExtensionStorage: class {
    set() {}
    static reloadWidget() {}
  },
}));
jest.mock("react-native-android-widget", () => ({
  requestWidgetUpdate: jest.fn(async () => undefined),
}));
jest.mock("../android/HomeWidgets", () => ({
  ANDROID_WIDGETS: ["NeedsYou"],
  androidWidget: () => ({}),
}));
jest.mock("expo-secure-store", () => ({
  setItem: (key: string, value: string) => {
    if (mockRefuseNextWrite) {
      mockRefuseNextWrite = false;
      throw new Error("Key store locked");
    }
    mockKeyStore.set(key, value);
  },
  getItemAsync: async (key: string) => mockKeyStore.get(key) ?? null,
  deleteItemAsync: async (key: string) => {
    if (mockHoldDelete) await new Promise<void>((resolve) => (mockFinishDelete = resolve));
    if (mockDeleteFails) throw new Error("Key store locked");
    mockKeyStore.delete(key);
  },
}));

const SNAPSHOT = JSON.stringify({ version: 1, updatedAt: 1, askToken: null, items: [] });

function settle() {
  return new Promise<void>((resolve) => setImmediate(resolve));
}

beforeEach(() => {
  jest.replaceProperty(Platform, "OS", "android");
  mockKeyStore.clear();
  mockDeleteFails = false;
  mockHoldDelete = false;
  mockRefuseNextWrite = false;
});

test("sign-out leaves the Android widget nothing to draw", async () => {
  saveWidgetSnapshot(SNAPSHOT);
  expect(await loadAndroidSnapshot()).not.toBeNull();

  saveWidgetSnapshot(null);
  await settle();

  expect(await loadAndroidSnapshot()).toBeNull();
});

test("a delete that fails still leaves nothing to read back", async () => {
  saveWidgetSnapshot(SNAPSHOT);
  mockDeleteFails = true;

  saveWidgetSnapshot(null);
  await settle();

  expect(await loadAndroidSnapshot()).toBeNull();
});

test("a failed sign-out delete that settles late keeps the next account's snapshot", async () => {
  saveWidgetSnapshot(SNAPSHOT);
  mockHoldDelete = true;
  mockDeleteFails = true;
  saveWidgetSnapshot(null);

  saveWidgetSnapshot(SNAPSHOT);
  mockFinishDelete();
  await settle();

  expect(await loadAndroidSnapshot()).not.toBeNull();
});

test("a refused write doesn't stop a failed sign-out delete from cleaning up", async () => {
  saveWidgetSnapshot(SNAPSHOT);
  mockHoldDelete = true;
  mockDeleteFails = true;
  saveWidgetSnapshot(null);

  mockRefuseNextWrite = true;
  expect(() => saveWidgetSnapshot(SNAPSHOT)).toThrow();
  jest.mocked(requestWidgetUpdate).mockClear();
  mockFinishDelete();
  await settle();

  expect(await loadAndroidSnapshot()).toBeNull();
  expect(requestWidgetUpdate).toHaveBeenCalled();
});
