import { QueryClient } from "@tanstack/react-query";

import { getHome, homeKeys, type HomeDashboard } from "@/lib/api/home";

import {
  clearHomeWidget,
  refreshHomeWidget,
  syncHomeWidget,
  takeWidgetDictation,
} from "../homeWidget";

const mockAppGroup = new Map<string, string>();
const mockReload = jest.fn();
const mockKeyStore = new Map<string, string>();
let mockSession: string | null = "session-a";
let mockUUID = 0;

jest.mock("@bacons/apple-targets", () => ({
  ExtensionStorage: class {
    set(key: string, value: string | undefined) {
      if (value === undefined) mockAppGroup.delete(key);
      else mockAppGroup.set(key, value);
    }
    static reloadWidget() {
      mockReload();
    }
  },
}));
jest.mock("expo-secure-store", () => ({
  getItem: (key: string) => mockKeyStore.get(key) ?? null,
  setItem: (key: string, value: string) => mockKeyStore.set(key, value),
  getItemAsync: async (key: string) => mockKeyStore.get(key) ?? null,
  deleteItemAsync: async (key: string) => mockKeyStore.delete(key),
}));
jest.mock("expo-crypto", () => ({ randomUUID: () => `pass-${++mockUUID}` }));
jest.mock("@/lib/auth/token", () => ({ sessionMark: () => mockSession }));
jest.mock("@/lib/api/home", () => ({
  ...jest.requireActual("@/lib/api/home"),
  getHome: jest.fn(),
}));

const SNAPSHOT_KEY = "home-widget-snapshot";
const PASS_KEY = "home-widget-ask-token";

const home: HomeDashboard = {
  attention: [
    {
      id: "a1",
      kind: "question",
      priority: "normal",
      title: "Which client is this for?",
      description: "",
      expert: null,
      primary_action: { label: "Answer", href: "/team" },
    },
  ],
  briefing: { completed_count: 0 },
  active_tasks: [],
  upcoming_tasks: [],
  team: { total: 1 },
  week: { run_count: 0 },
};

const client = new QueryClient({ defaultOptions: { queries: { gcTime: Infinity } } });
syncHomeWidget(client);

function stored() {
  const json = mockAppGroup.get(SNAPSHOT_KEY);
  return json ? JSON.parse(json) : null;
}

beforeEach(() => {
  mockAppGroup.clear();
  mockKeyStore.clear();
  mockReload.mockClear();
  mockSession = "session-a";
  client.clear();
});

test("each Home load leaves the widget a snapshot with a pass, and redraws it", () => {
  client.setQueryData(homeKeys.dashboard, home);

  expect(stored()).toMatchObject({
    version: 1,
    askToken: "pass-1",
    items: [{ id: "a1", kind: "question", title: "Which client is this for?", target: "team" }],
  });
  expect(mockKeyStore.get(PASS_KEY)).toBe("pass-1");
  expect(mockReload).toHaveBeenCalledTimes(1);

  client.setQueryData(homeKeys.dashboard, { ...home, attention: [] });
  expect(stored()).toMatchObject({ askToken: "pass-1", items: [] });
});

test("a load that lands after sign-out writes nothing", () => {
  mockSession = null;
  client.setQueryData(homeKeys.dashboard, home);
  expect(stored()).toBeNull();
});

test("the pass starts dictation once, and the widget gets a new one", () => {
  client.setQueryData(homeKeys.dashboard, home);
  const pass = stored().askToken;

  expect(takeWidgetDictation("someone-else's")).toBeUndefined();
  expect(takeWidgetDictation(pass)).toEqual(expect.any(Number));
  expect(takeWidgetDictation(pass)).toBeUndefined();
  expect(stored().askToken).not.toBe(pass);
  expect(stored().askToken).toBe(mockKeyStore.get(PASS_KEY));
});

test("sign-out empties the widget and spends its pass", () => {
  client.setQueryData(homeKeys.dashboard, home);
  const pass = stored().askToken;

  clearHomeWidget();

  expect(stored()).toBeNull();
  expect(takeWidgetDictation(pass)).toBeUndefined();
});

test("a refresh loads the Home feed even with Home closed", async () => {
  jest.mocked(getHome).mockResolvedValue(home);
  refreshHomeWidget();
  await new Promise<void>((resolve) => setImmediate(resolve));
  expect(getHome).toHaveBeenCalledTimes(1);
  expect(stored()?.items).toHaveLength(1);
});

test("a refresh while Home is loading starts a new load", async () => {
  let finishFirst: (value: HomeDashboard) => void = () => undefined;
  jest
    .mocked(getHome)
    .mockClear()
    .mockImplementationOnce(() => new Promise((resolve) => (finishFirst = resolve)))
    .mockResolvedValueOnce(home);
  void client.prefetchQuery({ queryKey: homeKeys.dashboard, queryFn: getHome });

  refreshHomeWidget();
  await new Promise<void>((resolve) => setImmediate(resolve));
  finishFirst({ ...home, attention: [] });
  await new Promise<void>((resolve) => setImmediate(resolve));

  expect(getHome).toHaveBeenCalledTimes(2);
  expect(stored()?.items).toHaveLength(1);
});

test("a new pass keeps the time the feed was loaded", () => {
  jest.useFakeTimers({ now: 1_000 });
  client.setQueryData(homeKeys.dashboard, home);
  const pass = stored().askToken;

  jest.setSystemTime(60_000);
  takeWidgetDictation(pass);
  jest.useRealTimers();

  expect(stored()).toMatchObject({ updatedAt: 1_000, askToken: mockKeyStore.get(PASS_KEY) });
});

test("no refresh while signed out", () => {
  jest.mocked(getHome).mockClear();
  mockSession = null;
  refreshHomeWidget();
  expect(getHome).not.toHaveBeenCalled();
});
