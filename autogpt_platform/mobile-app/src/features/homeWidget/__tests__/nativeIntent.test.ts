import { redirectSystemPath } from "@/app/+native-intent";
import { getHeldPrompt, releaseHeldPrompt } from "@/features/promptLink/heldPrompt";

const mockKeyStore = new Map<string, string>();

jest.mock("expo-secure-store", () => ({
  getItem: (key: string) => mockKeyStore.get(key) ?? null,
  setItem: (key: string, value: string) => mockKeyStore.set(key, value),
}));
jest.mock("expo-crypto", () => ({ randomUUID: () => "next-pass" }));
// No Shortcuts marker: only the widget's pass can start dictation here.
jest.mock("expo-file-system", () => ({
  Paths: { document: "file:///documents" },
  File: function File() {
    return { exists: false };
  },
}));
jest.mock("@/lib/session", () => ({
  queryClient: {
    cancelQueries: async () => undefined,
    invalidateQueries: async () => undefined,
  },
}));

const PASS_KEY = "home-widget-ask-token";

function open(path: string) {
  expect(redirectSystemPath({ path, initial: false })).toBe("/");
  return getHeldPrompt();
}

beforeEach(() => {
  releaseHeldPrompt();
  mockKeyStore.clear();
  mockKeyStore.set(PASS_KEY, "widget-pass");
});

test("the widget's Ask Otto opens a chat with Otto that starts listening", () => {
  const held = open("autogpt-app://prompt?dictate=1&dictationToken=widget-pass");
  expect(held).toMatchObject({ expertID: null, text: "" });
  expect(held?.dictationExpiresAt).toBeGreaterThan(Date.now());
});

test("the same link again opens the composer without the microphone", () => {
  open("autogpt-app://prompt?dictate=1&dictationToken=widget-pass");
  const again = open("autogpt-app://prompt?dictate=1&dictationToken=widget-pass");
  expect(again?.dictationExpiresAt).toBeUndefined();
});

test("another app asking for dictation gets the composer without the microphone", () => {
  expect(open("autogpt-app://prompt?dictate=1")?.dictationExpiresAt).toBeUndefined();
  expect(
    open("autogpt-app://prompt?dictate=1&dictationToken=guessed")?.dictationExpiresAt,
  ).toBeUndefined();
  expect(mockKeyStore.get(PASS_KEY)).toBe("widget-pass");
});

test("a widget row opens its own route", () => {
  const route = "autogpt-app://chat/0b6f3c1e-5d2a-4c8b-9f1e-2a3b4c5d6e7f";
  expect(redirectSystemPath({ path: route, initial: true })).toBe(route);
});
