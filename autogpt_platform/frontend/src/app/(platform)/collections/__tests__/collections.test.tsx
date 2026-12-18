import type { CollectionRowRecord } from "@/app/api/__generated__/models/collectionRowRecord";
import { server } from "@/mocks/mock-server";
import {
  fireEvent,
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
import { CollectionsList } from "../components/CollectionsList/CollectionsList";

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
      HttpResponse.json({
        collection: COLLECTION,
        limits: LIMITS,
        zone: "UTC",
      }),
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
    screen.getByText(
      "Holds up to 5,000 rows and 30 fields, 8 KB a row, not counting formulas.",
    ),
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

test("a time shows and edits in the zone the collection carries, naming it", async () => {
  const writes: { method: string; url: string; body: unknown }[] = [];
  serve(writes);
  const standup = row("r3", { what: "Standup", due: "2026-11-18T02:00:00Z" });
  server.use(
    http.get(BASE, () =>
      HttpResponse.json({
        collection: COLLECTION,
        limits: LIMITS,
        zone: "America/New_York",
      }),
    ),
    http.get(`${BASE}/rows`, () =>
      HttpResponse.json({ rows: [standup], total: 1, waiting: 0 }),
    ),
    // Not the zone to show: edits are read in the one the collection carries.
    http.get("/api/proxy/api/auth/user/timezone", () =>
      HttpResponse.json({ timezone: "Asia/Tokyo" }),
    ),
  );
  render(<CollectionViewPage />);

  expect(await screen.findByText("2026-11-17 21:00 EST")).toBeDefined();
  await userEvent.click(
    screen.getByRole("button", { name: "Edit due of Standup" }),
  );
  const box = screen.getByLabelText("due of Standup") as HTMLInputElement;
  expect([box.type, box.value]).toEqual(["datetime-local", "2026-11-17T21:00"]);
  fireEvent.change(box, { target: { value: "2026-11-17T22:30" } });
  fireEvent.blur(box);

  await waitFor(() =>
    expect(writes).toEqual([
      {
        method: "PATCH",
        url: expect.stringContaining("/rows/r3"),
        body: { values: { due: "2026-11-17T22:30" }, based_on: 3 },
      },
    ]),
  );
});

test("opening a cell and leaving it unchanged saves nothing", async () => {
  const writes: { method: string; url: string; body: unknown }[] = [];
  serve(writes);
  render(<CollectionViewPage />);
  const name = "Edit what of Send Brightline the revised quote";

  await userEvent.click(await screen.findByRole("button", { name }));
  await userEvent.tab();

  expect(await screen.findByRole("button", { name })).toBeDefined();
  expect(writes).toEqual([]);
});

test("an option holding a comma or a quote survives an edit of its cell", async () => {
  const writes: { method: string; url: string; body: unknown }[] = [];
  serve(writes);
  const clients = ["Acme, Inc", 'Pipe 5" wide'];
  render(
    <CollectionTable
      collectionID="col-1"
      columns={[
        { field: "what", type: "text" },
        { field: "clients", type: "multi_select", options: clients },
      ]}
      rows={[row("r4", { what: "Quote the pipe order", clients })]}
      total={1}
      readOnly={false}
    />,
  );

  await userEvent.click(
    screen.getByRole("button", {
      name: "Edit clients of Quote the pipe order",
    }),
  );
  const box = screen.getByLabelText("clients of Quote the pipe order");
  expect((box as HTMLInputElement).value).toBe('"Acme, Inc", "Pipe 5"" wide"');
  await userEvent.type(box, ", Brightline{Enter}");

  await waitFor(() => expect(writes).toHaveLength(1));
  expect(writes[0].body).toEqual({
    values: { clients: [...clients, "Brightline"] },
    based_on: 3,
  });
});

test("leaving a cell with Escape or Enter puts focus back on it", async () => {
  serve([]);
  render(<CollectionViewPage />);
  const name = "Edit what of Send Brightline the revised quote";

  for (const key of ["{Escape}", "{Enter}"]) {
    await userEvent.click(await screen.findByRole("button", { name }));
    await userEvent.keyboard(key);

    await waitFor(() =>
      expect(document.activeElement).toBe(screen.getByRole("button", { name })),
    );
  }
});

test("an edit begun before the row changed is sent on the version it began on", async () => {
  const writes: { method: string; url: string; body: unknown }[] = [];
  serve(writes);
  function table(revision: number) {
    return (
      <CollectionTable
        collectionID="col-1"
        columns={[
          { field: "label", type: "text" },
          { field: "what", type: "text" },
        ]}
        rows={[row("r6", { label: "Oko", what: "Call" }, { revision })]}
        total={1}
        readOnly={false}
      />
    );
  }
  const { rerender } = render(table(3));

  await userEvent.click(
    screen.getByRole("button", { name: "Edit what of Oko" }),
  );
  rerender(table(4));
  const box = screen.getByLabelText("what of Oko");
  await userEvent.clear(box);
  await userEvent.type(box, "Call back{Enter}");

  await waitFor(() => expect(writes).toHaveLength(1));
  expect(writes[0].body).toEqual({
    values: { what: "Call back" },
    based_on: 3,
  });
});

test("an edit refused because the row changed keeps its text, and saving again replaces the row", async () => {
  const writes: { method: string; url: string; body: unknown }[] = [];
  serve(writes);
  // The row is at version 4 on the server: an edit on any other is refused.
  server.use(
    http.patch(`${BASE}/rows/:rowID`, async ({ request }) => {
      const body = (await request.json()) as { based_on?: number };
      writes.push({ method: request.method, url: request.url, body });
      return body.based_on === 4
        ? HttpResponse.json(QUOTE)
        : HttpResponse.json(
            { detail: "This row changed since you opened it" },
            { status: 409 },
          );
    }),
  );
  function table(revision: number) {
    return (
      <CollectionTable
        collectionID="col-1"
        columns={[
          { field: "label", type: "text" },
          { field: "what", type: "text" },
        ]}
        rows={[row("r6", { label: "Oko", what: "Call" }, { revision })]}
        total={1}
        readOnly={false}
      />
    );
  }
  const { rerender } = render(table(3));

  await userEvent.click(
    screen.getByRole("button", { name: "Edit what of Oko" }),
  );
  rerender(table(4));
  await userEvent.clear(screen.getByLabelText("what of Oko"));
  await userEvent.type(
    screen.getByLabelText("what of Oko"),
    "Call back{Enter}",
  );
  await waitFor(() =>
    expect(mockToast).toHaveBeenCalledWith(
      expect.objectContaining({
        title: "This row changed since you opened it",
        description: "Save again to replace it with yours.",
      }),
    ),
  );
  const box = screen.getByLabelText("what of Oko") as HTMLInputElement;
  expect(box.value).toBe("Call back");
  await userEvent.type(box, "{Enter}");

  await waitFor(() =>
    expect(
      writes.map((w) => (w.body as { based_on: number }).based_on),
    ).toEqual([3, 4]),
  );
  await waitFor(() =>
    expect(screen.queryByLabelText("what of Oko")).toBeNull(),
  );
});

test("a select cell can be emptied once it holds an option", async () => {
  const writes: { method: string; url: string; body: unknown }[] = [];
  serve(writes);
  render(
    <CollectionTable
      collectionID="col-1"
      columns={[
        { field: "what", type: "text" },
        { field: "status", type: "select", options: ["Booked", "Paid"] },
      ]}
      rows={[row("r5", { what: "Pay the Nordkai invoice", status: "Booked" })]}
      total={1}
      readOnly={false}
    />,
  );

  fireEvent.click(
    screen.getByRole("combobox", { name: "status of Pay the Nordkai invoice" }),
  );
  fireEvent.click(await screen.findByRole("option", { name: "No value" }));

  await waitFor(() => expect(writes).toHaveLength(1));
  expect(writes[0].body).toEqual({ values: { status: null }, based_on: 3 });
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

test("a list that fails to load says so instead of offering a first collection", async () => {
  server.use(
    http.get("/api/proxy/api/collections", () =>
      HttpResponse.json({ detail: "Database busy" }, { status: 500 }),
    ),
  );
  render(<CollectionsList />);

  expect(
    await screen.findByText(/error when retrieving your collections/),
  ).toBeDefined();
  expect(screen.queryByText("No collections yet")).toBeNull();
});

test("rows that fail to load say so instead of reporting an empty table", async () => {
  serve([]);
  server.use(
    http.get(`${BASE}/rows`, () =>
      HttpResponse.json({ detail: "Database busy" }, { status: 500 }),
    ),
  );
  render(<CollectionViewPage />);

  expect(
    await screen.findByText(/error when retrieving this collection's rows/),
  ).toBeDefined();
  expect(screen.queryByText("No rows.")).toBeNull();
});

test("a search that fails says so instead of reporting no rows", async () => {
  serve([]);
  server.use(
    http.get(`${BASE}/rows`, ({ request }) =>
      new URL(request.url).searchParams.get("search")
        ? HttpResponse.json({ detail: "Database busy" }, { status: 500 })
        : HttpResponse.json({ rows: [QUOTE], total: 1, waiting: 0 }),
    ),
  );
  render(<CollectionViewPage />);

  await userEvent.type(await screen.findByLabelText("Search rows"), "quote");

  expect(
    await screen.findByText("Couldn't load the matching rows."),
  ).toBeDefined();
  expect(screen.queryByText("No rows.")).toBeNull();
  expect(screen.getByRole("button", { name: "Try again" })).toBeDefined();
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
      /Its 2 rows go with it, and workflows that add rows to it will start a new, empty one./,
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
  try {
    await userEvent.click(screen.getByRole("button", { name: "Export CSV" }));
  } finally {
    vi.unstubAllGlobals();
  }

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

test("Enter and then Tab before the save lands saves the edit once", async () => {
  mockToast.mockClear();
  const sent: number[] = [];
  let release = () => {};
  const held = new Promise<void>((resolve) => (release = resolve));
  let revision = 3;
  server.use(
    http.patch(`${BASE}/rows/:rowID`, async ({ request }) => {
      const body = (await request.json()) as { based_on: number };
      sent.push(body.based_on);
      await held;
      if (body.based_on !== revision) {
        return HttpResponse.json(
          { detail: "This row changed since you opened it" },
          { status: 409 },
        );
      }
      revision += 1;
      return HttpResponse.json({ ...QUOTE, revision });
    }),
  );
  render(
    <CollectionTable
      collectionID="col-1"
      columns={[
        { field: "label", type: "text" },
        { field: "what", type: "text" },
      ]}
      rows={[row("r6", { label: "Oko", what: "Call" })]}
      total={1}
      readOnly={false}
    />,
  );

  await userEvent.click(
    screen.getByRole("button", { name: "Edit what of Oko" }),
  );
  const box = screen.getByLabelText("what of Oko");
  await userEvent.clear(box);
  await userEvent.type(box, "Call back{Enter}");
  await waitFor(() => expect(sent).toHaveLength(1));
  await userEvent.tab();
  release();

  expect(
    await screen.findByRole("button", { name: "Edit what of Oko" }),
  ).toBeDefined();
  expect(sent).toEqual([3]);
  expect(mockToast).not.toHaveBeenCalled();
});

test("saves in one row before the table refreshes each start from the last one's version", async () => {
  mockToast.mockClear();
  const sent: number[] = [];
  let revision = 3;
  let rowReads = 0;
  let releaseRows = () => {};
  const rowsHeld = new Promise<void>((resolve) => (releaseRows = resolve));
  const fields = [...COLLECTION.fields, { name: "paid", type: "checkbox" }];
  const kickoff = { ...KICKOFF, values: { ...KICKOFF.values, paid: false } };
  async function save(request: Request) {
    const body = (await request.json()) as { based_on: number };
    sent.push(body.based_on);
    if (body.based_on !== revision) {
      return HttpResponse.json(
        { detail: "This row changed since you opened it" },
        { status: 409 },
      );
    }
    revision += 1;
    return HttpResponse.json({ ...kickoff, revision });
  }
  server.use(
    http.get(BASE, () =>
      HttpResponse.json({
        collection: { ...COLLECTION, fields },
        limits: LIMITS,
      }),
    ),
    // Only the first read answers until the end: the table keeps version 3.
    http.get(`${BASE}/rows`, async () => {
      rowReads += 1;
      if (rowReads > 1) await rowsHeld;
      return HttpResponse.json({ rows: [kickoff], total: 1, waiting: 1 });
    }),
    http.patch(`${BASE}/rows/:rowID`, ({ request }) => save(request)),
    http.post(`${BASE}/rows/:rowID/accept`, ({ request }) => save(request)),
  );
  render(<CollectionViewPage />);
  const label = "Book Oko Studio's kickoff";

  await userEvent.click(
    await screen.findByRole("checkbox", { name: `done of ${label}` }),
  );
  // The refetch a save asks for is how its answer shows it has been read.
  await waitFor(() => expect(rowReads).toBeGreaterThanOrEqual(2));
  await userEvent.click(
    screen.getByRole("checkbox", { name: `paid of ${label}` }),
  );
  await waitFor(() => expect(rowReads).toBeGreaterThanOrEqual(3));
  await userEvent.click(
    screen.getByRole("button", {
      name: `Kickoff planner wrote a newer due of ${label}`,
    }),
  );
  await userEvent.click(
    await screen.findByRole("button", { name: "Use 2026-12-04" }),
  );
  await waitFor(() => expect(sent).toHaveLength(3));
  releaseRows();

  expect(sent).toEqual([3, 4, 5]);
  await waitFor(() => expect(rowReads).toBeGreaterThanOrEqual(4));
  expect(mockToast).not.toHaveBeenCalled();
});

test("a date cell holding a timestamp opens with it and keeps the time when saved", async () => {
  const writes: { method: string; url: string; body: unknown }[] = [];
  serve(writes);
  render(
    <CollectionTable
      collectionID="col-1"
      columns={[
        { field: "label", type: "text" },
        { field: "due", type: "date", zone: "America/New_York" },
      ]}
      rows={[row("r8", { label: "Oko", due: "2026-11-22T14:00:00Z" })]}
      total={1}
      readOnly={false}
    />,
  );

  await userEvent.click(
    screen.getByRole("button", { name: "Edit due of Oko" }),
  );
  const box = screen.getByLabelText("due of Oko") as HTMLInputElement;
  expect(box.type).toBe("datetime-local");
  expect(box.value).toBe("2026-11-22T09:00");
  fireEvent.change(box, { target: { value: "2026-11-23T09:30" } });
  await userEvent.type(box, "{Enter}");

  await waitFor(() => expect(writes).toHaveLength(1));
  expect(writes[0].body).toEqual({
    values: { due: "2026-11-23T09:30" },
    based_on: 3,
  });
});

test("a collection that fails to load offers a retry instead of reading as gone", async () => {
  serve([]);
  let failing = true;
  server.use(
    http.get(BASE, () =>
      failing
        ? HttpResponse.json({ detail: "Database busy" }, { status: 500 })
        : HttpResponse.json({ collection: COLLECTION, limits: LIMITS }),
    ),
  );
  render(<CollectionViewPage />);

  expect(
    await screen.findByText(/error when retrieving this collection:/),
  ).toBeDefined();
  expect(
    screen.queryByText("This collection is no longer available"),
  ).toBeNull();
  failing = false;
  await userEvent.click(screen.getByRole("button", { name: "Try Again" }));

  expect(
    await screen.findByRole("heading", { name: "Follow-ups" }),
  ).toBeDefined();
});

test("a phone cell shows the number as typed and offers to call it", async () => {
  render(
    <CollectionTable
      collectionID="col-1"
      columns={[
        { field: "what", type: "text" },
        { field: "phone", type: "text.phone" },
      ]}
      rows={[
        row("r7", { what: "Ring Nordkai back", phone: "+31 20 555 0134" }),
      ]}
      total={1}
      readOnly={false}
    />,
  );

  const call = await screen.findByRole("link", { name: "Call" });
  expect(call.getAttribute("href")).toBe("tel:+31205550134");
  expect(call.getAttribute("target")).toBeNull();
  expect(
    screen.getByRole("button", { name: "Edit phone of Ring Nordkai back" })
      .textContent,
  ).toBe("+31 20 555 0134");
});
