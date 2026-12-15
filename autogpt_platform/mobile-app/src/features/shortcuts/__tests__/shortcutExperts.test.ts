import { QueryClient } from "@tanstack/react-query";

import { expertKeys, type Expert } from "@/lib/api/experts";

import { clearShortcutExperts, syncShortcutExperts } from "../shortcutExperts";

const mockFiles = new Map<string, string>();
const mockWrite = jest.fn();

jest.mock("expo-file-system", () => ({
  Paths: { document: "file:///documents" },
  File: function File(dir: string, name: string) {
    const uri = `${dir}/${name}`;
    return {
      get exists() {
        return mockFiles.has(uri);
      },
      write: async (text: string) => {
        mockWrite(text);
        mockFiles.set(uri, text);
      },
      delete: () => mockFiles.delete(uri),
    };
  },
}));

const URI = "file:///documents/shortcut-experts.json";

function expert(id: string, name: string, jobTitle: string | null = null): Expert {
  return {
    id,
    name,
    role: "Finance",
    job_title: jobTitle,
    avatar_url: "https://example.com/a.png",
    tagline: "Keeps the books",
    categories: [],
    last_run_at: null,
    last_run_status: null,
    schedules_paused_at: null,
    setup_status: "ready",
    source_template_id: null,
  };
}

async function settle() {
  await new Promise<void>((resolve) => setImmediate(resolve));
}

afterEach(() => {
  clearShortcutExperts();
  mockFiles.clear();
  mockWrite.mockClear();
});

test("keeps the team's ids, names and roles for Shortcuts, and nothing else", async () => {
  const client = new QueryClient({ defaultOptions: { queries: { gcTime: Infinity } } });
  syncShortcutExperts(client);

  client.setQueryData(expertKeys.list, [expert("e1", "Mina", "CFO"), expert("e2", "Leo")]);
  await settle();

  expect(JSON.parse(mockFiles.get(URI) ?? "null")).toEqual([
    { id: "e1", name: "Mina", role: "CFO" },
    { id: "e2", name: "Leo", role: "Finance" },
  ]);
});

test("writes only when the team changes, and never for other queries", async () => {
  const client = new QueryClient({ defaultOptions: { queries: { gcTime: Infinity } } });
  syncShortcutExperts(client);

  client.setQueryData(["home"], { anything: true });
  client.setQueryData(expertKeys.list, [expert("e1", "Mina")]);
  client.setQueryData(expertKeys.list, [expert("e1", "Mina")]);
  await settle();
  expect(mockWrite).toHaveBeenCalledTimes(1);

  client.setQueryData(expertKeys.list, [expert("e1", "Mina Park")]);
  await settle();

  expect(mockWrite).toHaveBeenCalledTimes(2);
  expect(mockFiles.get(URI)).toContain("Mina Park");
});

test("sign-out deletes the copy", async () => {
  const client = new QueryClient({ defaultOptions: { queries: { gcTime: Infinity } } });
  syncShortcutExperts(client);
  client.setQueryData(expertKeys.list, [expert("e1", "Mina")]);
  await settle();
  expect(mockFiles.has(URI)).toBe(true);

  clearShortcutExperts();

  expect(mockFiles.has(URI)).toBe(false);
});
