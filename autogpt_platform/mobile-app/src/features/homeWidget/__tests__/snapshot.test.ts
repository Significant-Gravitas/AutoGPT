import type { HomeDashboard } from "@/lib/api/home";

import { askOttoLink, readWidgetSnapshot, widgetLink, widgetSnapshot } from "../snapshot";

const SESSION = "0b6f3c1e-5d2a-4c8b-9f1e-2a3b4c5d6e7f";
const NOW = 1_800_000_000_000;
const mina = { id: "e1", name: "Mina", role: "Finance", avatar_url: null };

function dashboard(overrides: Partial<HomeDashboard> = {}): HomeDashboard {
  return {
    attention: [],
    briefing: { completed_count: 0 },
    active_tasks: [],
    upcoming_tasks: [],
    team: { total: 1 },
    week: { run_count: 0 },
    ...overrides,
  };
}

function attention(id: string, href: string, title = `Item ${id}`) {
  return {
    id,
    kind: "approval" as const,
    priority: "high" as const,
    title,
    description: "Private details the widget never shows",
    expert: mina,
    primary_action: { label: "Review", href },
  };
}

test("keeps what needs you, then what is running, with titles and app routes only", () => {
  const snapshot = widgetSnapshot(
    dashboard({
      attention: [attention("a1", `/copilot?sessionId=${SESSION}`), attention("a2", "/team")],
      active_tasks: [{ id: "r1", title: "Weekly report", status: "running", expert: null }],
    }),
    "pass-1",
    NOW,
  );

  expect(snapshot).toEqual({
    version: 1,
    updatedAt: NOW,
    askToken: "pass-1",
    items: [
      { id: "a1", kind: "approval", title: "Item a1", detail: "Mina · Needs you", target: `chat/${SESSION}` },
      { id: "a2", kind: "approval", title: "Item a2", detail: "Mina · Needs you", target: "team" },
      { id: "r1", kind: "running", title: "Weekly report", detail: "Working now", target: "" },
    ],
  });
  expect(JSON.stringify(snapshot)).not.toContain("Private details");
});

test("shows at most three items, and queued work as up next", () => {
  const snapshot = widgetSnapshot(
    dashboard({
      active_tasks: ["1", "2", "3", "4"].map((id) => ({
        id,
        title: `Run ${id}`,
        status: "queued" as const,
        expert: mina,
      })),
    }),
    null,
    NOW,
  );
  expect(snapshot.items.map((item) => item.id)).toEqual(["1", "2", "3"]);
  expect(snapshot.items[0].detail).toBe("Mina · Up next");
});

test("a link to a web page or another site opens the app's Home, never the link", () => {
  const snapshot = widgetSnapshot(
    dashboard({
      attention: [
        attention("w", "/library/agents/x"),
        attention("x", "https://evil.example/copilot"),
        attention("y", "//evil.example"),
        attention("z", "/copilot?sessionId=not-a-session"),
      ],
    }),
    null,
    NOW,
  );
  expect(snapshot.items.map((item) => item.target)).toEqual(["", "", ""]);
});

test("rows open the chat, the team or Home, and nothing else", () => {
  expect(widgetLink(`chat/${SESSION}`)).toBe(`autogpt-app://chat/${SESSION}`);
  expect(widgetLink("team")).toBe("autogpt-app://team");
  expect(widgetLink("")).toBe("autogpt-app://");
  expect(widgetLink("chat/../../settings")).toBe("autogpt-app://");
  expect(widgetLink("https://evil.example")).toBe("autogpt-app://");
});

test("Ask Otto asks for the microphone only with the app's pass", () => {
  expect(askOttoLink(null)).toBe("autogpt-app://prompt");
  expect(askOttoLink("pass-1")).toBe("autogpt-app://prompt?dictate=1&dictationToken=pass-1");
});

test("reading a stored snapshot drops anything the app didn't write", () => {
  const stored = widgetSnapshot(dashboard({ attention: [attention("a1", "/team")] }), "p", NOW);
  expect(readWidgetSnapshot(JSON.stringify(stored))).toEqual(stored);
  expect(readWidgetSnapshot(null)).toBeNull();
  expect(readWidgetSnapshot("not json")).toBeNull();
  expect(readWidgetSnapshot(JSON.stringify({ version: 2, items: [] }))).toBeNull();
  expect(
    readWidgetSnapshot(JSON.stringify({ ...stored, items: [{ id: 1 }, ...stored.items] }))?.items,
  ).toEqual(stored.items);
});
