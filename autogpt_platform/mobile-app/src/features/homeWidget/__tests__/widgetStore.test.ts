import { Platform } from "react-native";

import { loadAndroidSnapshot, saveWidgetSnapshot } from "../widgetStore";

const mockKeyStore = new Map<string, string>();
let mockDeleteFails = false;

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
  setItem: (key: string, value: string) => mockKeyStore.set(key, value),
  getItemAsync: async (key: string) => mockKeyStore.get(key) ?? null,
  deleteItemAsync: async (key: string) => {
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
