import type { CollectionRowRecord } from "@/app/api/__generated__/models/collectionRowRecord";
import { server } from "@/mocks/mock-server";
import {
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { expect, test, vi } from "vitest";
import CollectionViewPage from "../[id]/page";
import { CollectionTable } from "../components/CollectionTable/CollectionTable";

const mockToast = vi.hoisted(() => vi.fn());

vi.mock("@/components/molecules/Toast/use-toast", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("@/components/molecules/Toast/use-toast")
  >()),
  useToast: () => ({ toast: mockToast, dismiss: vi.fn() }),
}));

const router = vi.hoisted(() => ({ push: vi.fn() }));

vi.mock("next/navigation", async (importOriginal) => ({
  ...(await importOriginal<typeof import("next/navigation")>()),
  useParams: () => ({ id: "col-1" }),
  usePathname: () => "/collections/col-1",
  useRouter: () => ({ push: router.push, replace: vi.fn(), refresh: vi.fn() }),
  useSearchParams: () => new URLSearchParams(),
}));

vi.mock("@/services/feature-flags/use-get-flag", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("@/services/feature-flags/use-get-flag")
  >()),
  useGetFlag: (flag: string) => flag === "collections",
  useFlagStatus: (flag: string) => ({
    enabled: flag === "collections",
    ready: true,
    answered: true,
  }),
}));

const BASE = "/api/proxy/api/collections/col-1";
const COLLECTION = {
  id: "col-1",
  name: "Follow-ups",
  fields: [
    { name: "what", type: "text" },
    { name: "due", type: "date" },
    { name: "done", type: "checkbox" },
  ],
  key_field: null,
  revision: 2,
  row_count: 2,
  updated_at: "2026-11-21T12:00:00Z",
};
const LIMITS = { collections: 50, rows: 5000, fields: 30, row_bytes: 8192 };

function row(
  id: string,
  values: Record<string, unknown>,
  extra: Partial<CollectionRowRecord> = {},
) {
  return {
    id,
    values,
    pending: {},
    manual_fields: [],
    written_by: "otto",
    revision: 3,
    created_at: new Date("2026-11-21T09:00:00Z"),
    updated_at: new Date("2026-11-21T09:00:00Z"),
    ...extra,
  };
}

const QUOTE = row("r1", {
  what: "Send Brightline the revised quote",
  due: "2026-11-27",
  done: false,
});
const KICKOFF = row(
  "r2",
  { what: "Book Oko Studio's kickoff", due: "2026-12-03", done: false },
  {
    pending: { due: "2026-12-04" },
    pending_from: {
      due: {
        writer: "workflow:g1",
        writer_name: "Kickoff planner",
        at: new Date("2026-11-21T10:00:00Z"),
        run_id: "run-4",
        library_agent_id: "lib-planner",
      },
    },
    manual_fields: ["due"],
    written_by: "user",
  },
);
const COLUMNS = COLLECTION.fields.map((f) => ({
  field: f.name,
  type: f.type as "text" | "date" | "checkbox",
}));

function serve(writes: { method: string; url: string; body: unknown }[]) {
  // A choice clears the held value, so the refetch after it unmounts the dot.
  let kickoff = KICKOFF;
  function chosen(due: string) {
    kickoff = {
      ...KICKOFF,
      values: { ...KICKOFF.values, due },
      pending: {},
      pending_from: {},
    };
    return HttpResponse.json(kickoff);
  }
  async function record(request: Request) {
    const body = ["DELETE", "GET"].includes(request.method)
      ? null
      : await request.json();
    writes.push({ method: request.method, url: request.url, body });
  }
  server.use(
    http.get(BASE, () =>
      HttpResponse.json({ collection: COLLECTION, limits: LIMITS }),
    ),
    http.get(`${BASE}/rows`, async ({ request }) => {
      if (new URL(request.url).searchParams.get("waiting") === "true") {
        await record(request);
        return HttpResponse.json({ rows: [], total: 0, waiting: 0 });
      }
      return HttpResponse.json({
        rows: [QUOTE, kickoff],
        total: 2,
        waiting: Object.keys(kickoff.pending ?? {}).length,
      });
    }),
    http.patch(`${BASE}/rows/:rowID`, async ({ request }) => {
      await record(request);
      return HttpResponse.json(QUOTE);
    }),
    http.post(`${BASE}/rows`, async ({ request }) => {
      await record(request);
      return HttpResponse.json(QUOTE);
    }),
    http.post(`${BASE}/rows/:rowID/accept`, async ({ request }) => {
      await record(request);
      return chosen("2026-12-04");
    }),
    http.post(`${BASE}/rows/:rowID/keep`, async ({ request }) => {
      await record(request);
      return chosen("2026-12-03");
    }),
    http.delete(`${BASE}/rows/:rowID`, async ({ request }) => {
      await record(request);
      return new HttpResponse(null, { status: 204 });
    }),
  );
}

test("the plain view shows the fields, the limits and every row", async () => {
  serve([]);

  render(<CollectionViewPage />);

  expect(
    await screen.findByRole("heading", { name: "Follow-ups" }),
  ).toBeDefined();
  expect(
    screen.getByText("Holds up to 5,000 rows and 30 fields, 8 KB a row."),
  ).toBeDefined();
  expect(
    await screen.findByText("Send Brightline the revised quote"),
  ).toBeDefined();
  expect(screen.getByText("Book Oko Studio's kickoff")).toBeDefined();
});

test("editing a cell sends the value and the version it was edited on", async () => {
  const writes: { method: string; url: string; body: unknown }[] = [];
  serve(writes);
  render(<CollectionViewPage />);

  await userEvent.click(
    await screen.findByRole("button", {
      name: "Edit what of Send Brightline the revised quote",
    }),
  );
  const box = screen.getByLabelText(
    "what of Send Brightline the revised quote",
  );
  await userEvent.clear(box);
  await userEvent.type(box, "Send Brightline the final quote{Enter}");

  await waitFor(() =>
    expect(writes).toEqual([
      {
        method: "PATCH",
        url: expect.stringContaining("/rows/r1"),
        body: {
          values: { what: "Send Brightline the final quote" },
          based_on: 3,
        },
      },
    ]),
  );
});

test("ticking a box, adding, deleting and accepting each reach their route", async () => {
  const writes: { method: string; url: string; body: unknown }[] = [];
  serve(writes);
  render(<CollectionViewPage />);

  await userEvent.click(
    await screen.findByRole("checkbox", {
      name: "done of Send Brightline the revised quote",
    }),
  );
  await waitFor(() => expect(writes).toHaveLength(1));
  await userEvent.click(
    screen.getByRole("button", {
      name: "Kickoff planner wrote a newer due of Book Oko Studio's kickoff",
    }),
  );
  await userEvent.click(
    await screen.findByRole("button", { name: "Use 2026-12-04" }),
  );
  await waitFor(() => expect(writes).toHaveLength(2));
  await userEvent.click(
    screen.getByRole("button", { name: "Delete Book Oko Studio's kickoff" }),
  );
  await waitFor(() => expect(writes).toHaveLength(3));
  await userEvent.click(screen.getByRole("button", { name: "Add row" }));
  const form = screen.getByRole("form", { name: "New row" });
  await userEvent.type(
    within(form).getByLabelText("what"),
    "Chase the Nordkai invoice",
  );
  await userEvent.click(within(form).getByRole("button", { name: "Add row" }));

  await waitFor(() => expect(writes).toHaveLength(4));
  expect(writes.map((w) => [w.method, w.body])).toEqual([
    ["PATCH", { values: { done: true }, based_on: 3 }],
    ["POST", { fields: ["due"], based_on: 3 }],
    ["DELETE", null],
    ["POST", { values: { what: "Chase the Nordkai invoice" } }],
  ]);
  expect(writes[1].url).toMatch(/\/rows\/r2\/accept$/);
});

test("a newer value waits behind a dot, and keeping mine says so and returns focus", async () => {
  const writes: { method: string; url: string; body: unknown }[] = [];
  serve(writes);
  render(<CollectionViewPage />);

  const marker = await screen.findByRole("button", {
    name: "Kickoff planner wrote a newer due of Book Oko Studio's kickoff",
  });
  expect(screen.queryByText(/newer value/)).toBeNull();
  await userEvent.click(marker);
  const popover = await screen.findByRole("dialog", {
    name: "Newer due of Book Oko Studio's kickoff",
  });
  expect(popover.textContent).toContain(
    "Kickoff planner wrote 2026-12-04 after you set 2026-12-03.",
  );
  expect(
    within(popover)
      .getByRole("link", { name: "See the run" })
      .getAttribute("href"),
  ).toBe("/library/agents/lib-planner?activeTab=runs&activeItem=run-4");
  await userEvent.click(
    within(popover).getByRole("button", { name: "Keep 2026-12-03" }),
  );

  await waitFor(() => expect(writes).toHaveLength(1));
  expect(writes[0].url).toMatch(/\/rows\/r2\/keep$/);
  expect(writes[0].body).toEqual({ fields: ["due"], based_on: 3 });
  expect(
    await screen.findByText(
      "Kept 2026-12-03 for due of Book Oko Studio's kickoff",
    ),
  ).toBeDefined();
  await waitFor(() =>
    expect(document.activeElement?.getAttribute("aria-label")).toBe(
      "Edit due of Book Oko Studio's kickoff",
    ),
  );
});

test("the waiting chip asks for only the rows with a newer value", async () => {
  const writes: { method: string; url: string; body: unknown }[] = [];
  serve(writes);
  render(<CollectionViewPage />);

  const chip = await screen.findByRole("button", { name: "1 update waiting" });
  expect(chip.getAttribute("aria-pressed")).toBe("false");
  await userEvent.click(chip);

  expect(await screen.findByText("No updates waiting.")).toBeDefined();
  expect(
    screen
      .getByRole("button", { name: "No updates waiting" })
      .getAttribute("aria-pressed"),
  ).toBe("true");
  expect(writes.some((w) => w.url.includes("waiting=true"))).toBe(true);
  await userEvent.click(screen.getByRole("button", { name: "Show all rows" }));
  expect(await screen.findByText("Book Oko Studio's kickoff")).toBeDefined();
});

test("a read-only table offers no choice, and a value with no record still shows", async () => {
  serve([]);
  const unrecorded = row(
    "r3",
    { what: "Renew the Westpier lease", due: "2026-12-10", done: false },
    { pending: { due: null } },
  );
  render(
    <CollectionTable
      collectionID="col-1"
      columns={COLUMNS}
      rows={[KICKOFF, unrecorded]}
      total={2}
      waiting={2}
      readOnly
    />,
  );

  await userEvent.click(
    screen.getByRole("button", {
      name: "Kickoff planner wrote a newer due of Book Oko Studio's kickoff",
    }),
  );
  const popover = await screen.findByRole("dialog");
  expect(
    within(popover).queryByRole("button", { name: /Use|Keep/ }),
  ).toBeNull();
  expect(
    within(popover)
      .getByRole("link", { name: "Open the collection to choose" })
      .getAttribute("href"),
  ).toBe("/collections/col-1");
  await userEvent.keyboard("{Escape}");
  await userEvent.click(
    screen.getByRole("button", {
      name: "Someone wrote a newer due of Renew the Westpier lease",
    }),
  );
  expect((await screen.findByRole("dialog")).textContent).toContain(
    "Someone cleared this after you set 2026-12-10.",
  );
});

test("an edit on a row that changed since is refused and says so", async () => {
  serve([]);
  server.use(
    http.patch(`${BASE}/rows/:rowID`, () =>
      HttpResponse.json(
        {
          detail: "This row changed since you opened it",
          row: { ...QUOTE, values: { ...QUOTE.values, done: true } },
        },
        { status: 409 },
      ),
    ),
  );
  render(<CollectionViewPage />);

  await userEvent.click(
    await screen.findByRole("checkbox", {
      name: "done of Send Brightline the revised quote",
    }),
  );

  await waitFor(() =>
    expect(mockToast).toHaveBeenCalledWith(
      expect.objectContaining({
        title: "This row changed since you opened it",
      }),
    ),
  );
});

test("deleting a collection asks first, then returns to the list", async () => {
  const deleted = vi.fn();
  serve([]);
  server.use(
    http.delete(BASE, () => {
      deleted();
      return new HttpResponse(null, { status: 204 });
    }),
  );
  render(<CollectionViewPage />);

  await userEvent.click(
    await screen.findByRole("button", { name: "Delete collection" }),
  );
  expect(
    await screen.findByText(
      /Its 2 rows go with it, and workflows that write to it will start a new, empty one./,
    ),
  ).toBeDefined();
  expect(deleted).not.toHaveBeenCalled();
  await userEvent.click(screen.getByRole("button", { name: "Delete" }));

  await waitFor(() =>
    expect(router.push).toHaveBeenCalledWith("/pages?tab=collections"),
  );
  expect(deleted).toHaveBeenCalledTimes(1);
});

test("another account's collection reads as no longer available", async () => {
  server.use(
    http.get(BASE, () =>
      HttpResponse.json({ detail: "Not found" }, { status: 404 }),
    ),
    http.get(`${BASE}/rows`, () =>
      HttpResponse.json({ detail: "Not found" }, { status: 404 }),
    ),
  );

  render(<CollectionViewPage />);

  expect(
    await screen.findByText("This collection is no longer available"),
  ).toBeDefined();
  expect(screen.queryByRole("table")).toBeNull();
});

test("the plain view renames a field and exports its rows", async () => {
  const changes: unknown[] = [];
  const assign = vi.fn();
  serve([]);
  server.use(
    http.patch(BASE, async ({ request }) => {
      changes.push(await request.json());
      return HttpResponse.json({ collection: COLLECTION, limits: LIMITS });
    }),
  );
  render(<CollectionViewPage />);

  const name = await screen.findByLabelText("Name of what");
  await userEvent.clear(name);
  await userEvent.type(name, "task{Enter}");
  await waitFor(() =>
    expect(changes).toEqual([
      { rename_fields: [{ field: "what", to: "task" }] },
    ]),
  );
  // The download navigates away; stubbed last, since requests read the location.
  vi.stubGlobal("location", { ...window.location, assign });
  await userEvent.click(screen.getByRole("button", { name: "Export CSV" }));
  vi.unstubAllGlobals();

  expect(assign).toHaveBeenCalledWith(
    "/api/proxy/api/collections/col-1/export",
  );
});

test("a value waiting in a field the table hides marks the row's Open button", async () => {
  serve([]);
  render(
    <CollectionTable
      collectionID="col-1"
      columns={COLUMNS.filter((c) => c.field !== "due")}
      rows={[KICKOFF]}
      total={1}
      waiting={1}
      readOnly={false}
    />,
  );

  expect(
    screen.getByRole("button", {
      name: "Open Book Oko Studio's kickoff, 1 update waiting",
    }),
  ).toBeDefined();
  expect(
    screen.queryByRole("button", { name: /wrote a newer due/ }),
  ).toBeNull();
});

test("a value Otto holds links the chat it came from", async () => {
  serve([]);
  const fromChat = {
    ...KICKOFF,
    pending_from: {
      due: {
        writer: "otto",
        writer_name: "Otto",
        at: new Date("2026-11-21T10:00:00Z"),
        session_id: "chat-1",
      },
    },
  };
  render(
    <CollectionTable
      collectionID="col-1"
      columns={COLUMNS}
      rows={[fromChat]}
      total={1}
      waiting={1}
      readOnly={false}
    />,
  );

  await userEvent.click(
    screen.getByRole("button", {
      name: "Otto wrote a newer due of Book Oko Studio's kickoff",
    }),
  );
  const popover = await screen.findByRole("dialog");
  expect(
    within(popover)
      .getByRole("link", { name: "See the chat" })
      .getAttribute("href"),
  ).toBe("/copilot?sessionId=chat-1");
  expect(
    within(popover).queryByRole("link", { name: "See the run" }),
  ).toBeNull();
});
