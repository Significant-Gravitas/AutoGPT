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
import type {
  TableColumn,
  TableRow,
} from "../components/CollectionTable/helpers";
import { useRowWrites } from "../components/CollectionTable/useRowWrites";
import { RowFields } from "../components/RowView/components/RowFields";

const toast = vi.hoisted(() => vi.fn());

vi.mock("@/components/molecules/Toast/use-toast", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("@/components/molecules/Toast/use-toast")
  >()),
  useToast: () => ({ toast, dismiss: vi.fn() }),
}));

vi.mock("next/navigation", async (importOriginal) => ({
  ...(await importOriginal<typeof import("next/navigation")>()),
  useParams: () => ({ id: "invoices" }),
  usePathname: () => "/collections/invoices",
  useRouter: () => ({ push: vi.fn(), replace: vi.fn(), refresh: vi.fn() }),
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

const API = "/api/proxy/api/collections";
const LIMITS = { collections: 50, rows: 5000, fields: 30, row_bytes: 8192 };
const INVOICES = {
  id: "invoices",
  name: "Invoices",
  fields: [
    { name: "invoice", type: "text" },
    { name: "amount", type: "number", unit: "$" },
    { name: "memo", type: "text" },
  ],
  key_field: "invoice",
  title_field: null,
  revision: 2,
  row_count: 1,
  updated_at: "2026-11-21T12:00:00Z",
};
const LINES = {
  ...INVOICES,
  id: "lines",
  name: "Invoice lines",
  fields: [
    { name: "line", type: "text" },
    { name: "invoice", type: "link", target: "invoices", owns: true },
  ],
  key_field: null,
};
const INV7 = {
  id: "r1",
  key: "INV-7",
  values: { invoice: "INV-7", amount: 340, memo: "Customs\nand freight" },
  pending: { amount: 3500 },
  pending_from: {
    amount: {
      writer: "workflow:g1",
      writer_name: "Invoice intake",
      at: "2026-11-21T14:05:00Z",
    },
  },
  manual_fields: ["amount"],
  written_by: "workflow:g1",
  revision: 4,
  created_at: "2026-11-21T09:00:00Z",
  updated_at: "2026-11-21T14:02:00Z",
};
const LONG_MEMO = "Customs ".repeat(40);
const HISTORY = [
  {
    id: "h7",
    at: "2026-11-21T14:09:00Z",
    row_id: "r1",
    row_title: "INV-7",
    writer: "otto",
    kind: "changed",
    changes: { memo: { old: LONG_MEMO, new: "Customs only" } },
    session_id: "chat-1",
  },
  {
    id: "h6",
    at: "2026-11-21T14:08:00Z",
    row_id: "r1",
    row_title: "INV-7",
    writer: "user",
    kind: "kept",
    changes: { amount: { old: 340, new: 3600 } },
  },
  {
    id: "h5",
    at: "2026-11-21T14:07:00Z",
    row_id: "r1",
    row_title: "INV-7",
    writer: "workflow:g1",
    kind: "changed",
    changes: { memo: { old: null, new: LONG_MEMO } },
    run_id: "run-3",
    library_agent_id: "lib-sync",
  },
  {
    id: "h4",
    at: "2026-11-21T14:06:00Z",
    row_id: "r1",
    row_title: "INV-7",
    writer: "rule:rule-1",
    kind: "rule_ran",
    changes: {},
    ran: {
      rule: "Chase overdue",
      workflow: "Send a reminder",
      library_agent_id: "lib-remind",
      run_id: "run-9",
    },
    run_id: "run-9",
    library_agent_id: "lib-remind",
  },
  {
    id: "h4a",
    at: "2026-11-21T14:05:30Z",
    row_id: "r1",
    row_title: "INV-7",
    writer: "rule:rule-2",
    kind: "rule_ran",
    changes: {},
    // Its workflow was deleted since, so the read resolved no library entry.
    ran: {
      rule: "Escalate",
      workflow: "Notify finance",
      library_agent_id: "lib-gone",
      run_id: "run-8",
    },
    run_id: "run-8",
    library_agent_id: null,
  },
  {
    id: "h3",
    at: "2026-11-21T14:05:00Z",
    row_id: "r1",
    row_title: "INV-7",
    writer: "workflow:g1",
    kind: "held",
    changes: { amount: { old: 340, new: 3500 } },
  },
  {
    id: "h2",
    at: "2026-11-21T14:02:00Z",
    row_id: "r1",
    row_title: "INV-7",
    writer: "user",
    kind: "changed",
    changes: { amount: { old: 3400, new: 340 } },
  },
  {
    id: "h1",
    at: "2026-11-21T09:00:00Z",
    row_id: "r1",
    row_title: "INV-7",
    writer: "workflow:g1",
    kind: "created",
    changes: {},
  },
];
const NOTE = {
  id: "n1",
  row_id: "r1",
  author: "expert:e1",
  body: "Asked the supplier for a credit note.",
  created_at: "2026-11-21T15:00:00Z",
};
const RELATED = {
  collection_id: "lines",
  collection_name: "Invoice lines",
  field: "invoice",
  count: 2,
  title_field: "line",
};

function line(id: string, text: string) {
  return {
    ...INV7,
    id,
    key: null,
    values: { line: text, invoice: "r1" },
    pending: {},
    manual_fields: [],
    written_by: "user",
  };
}

interface Write {
  method: string;
  url: string;
  body: unknown;
}

function serve(writes: Write[]) {
  const notes = [NOTE];
  let row: Record<string, unknown> = INV7;
  async function record(method: string, request: Request) {
    const text = await request.text();
    writes.push({
      method,
      url: request.url,
      body: text ? JSON.parse(text) : null,
    });
  }
  server.use(
    http.get(`${API}/invoices`, () =>
      HttpResponse.json({ collection: INVOICES, limits: LIMITS }),
    ),
    http.get(`${API}/lines`, () =>
      HttpResponse.json({ collection: LINES, limits: LIMITS }),
    ),
    http.get(`${API}/invoices/rows`, () =>
      HttpResponse.json({ rows: [INV7], total: 1 }),
    ),
    http.get(`${API}/invoices/rows/r1`, () =>
      HttpResponse.json({
        row,
        related: [RELATED],
        notes,
        history: HISTORY,
      }),
    ),
    http.get(`${API}/lines/rows/l9`, () =>
      HttpResponse.json({
        row: line("l9", ""),
        related: [],
        notes: [],
        history: [],
      }),
    ),
    http.get(`${API}/invoices/rows/r1/related`, ({ request }) => {
      const params = new URL(request.url).searchParams;
      expect(params.get("linking")).toBe("lines");
      expect(params.get("field")).toBe("invoice");
      return HttpResponse.json({
        rows: [line("l1", "Customs fee"), line("l2", "Freight")],
        total: 2,
      });
    }),
    http.post(`${API}/invoices/rows/r1/accept`, async ({ request }) => {
      await record("POST", request);
      row = {
        ...INV7,
        values: { ...INV7.values, amount: 3500 },
        pending: {},
        pending_from: {},
        manual_fields: [],
        revision: 5,
      };
      return HttpResponse.json(row);
    }),
    http.post(`${API}/invoices/rows/r1/keep`, async ({ request }) => {
      await record("POST", request);
      row = { ...INV7, pending: {}, pending_from: {}, revision: 5 };
      return HttpResponse.json(row);
    }),
    http.post(`${API}/invoices/rows/r1/notes`, async ({ request }) => {
      await record("POST", request);
      const added = {
        ...NOTE,
        id: "n2",
        author: "user",
        body: "Paid on the 3rd.",
      };
      notes.unshift(added);
      return HttpResponse.json(added);
    }),
    http.delete(
      `${API}/invoices/rows/r1/notes/:noteID`,
      async ({ request, params }) => {
        await record("DELETE", request);
        const at = notes.findIndex((note) => note.id === params.noteID);
        if (at !== -1) notes.splice(at, 1);
        return new HttpResponse(null, { status: 204 });
      },
    ),
    http.post(`${API}/lines/rows`, async ({ request }) => {
      await record("POST", request);
      return HttpResponse.json(line("l9", ""));
    }),
  );
}

async function openInvoice() {
  render(<CollectionViewPage />);
  await userEvent.click(
    await screen.findByRole("button", { name: "Open INV-7" }),
  );
  return screen.findByRole("dialog");
}

test("a row opens with every field, its held value and who changed what", async () => {
  const writes: Write[] = [];
  serve(writes);
  const panel = within(await openInvoice());

  expect(await panel.findByRole("heading", { name: "INV-7" })).toBeDefined();
  expect(panel.getByText("Customs and freight")).toBeDefined();
  expect(panel.queryByText(/has a newer value/)).toBeNull();
  expect(
    panel.getByText("You changed amount from $3,400 to $340"),
  ).toBeDefined();
  expect(
    panel.getByText(
      "A workflow wrote a newer amount: $3,500. Yours ($340) stayed.",
    ),
  ).toBeDefined();
  expect(
    panel.getByText("You kept your amount ($340) over $3,600"),
  ).toBeDefined();
  expect(panel.getByText("A workflow added INV-7")).toBeDefined();
  expect(
    panel.getByText("The rule \u201cChase overdue\u201d ran Send a reminder"),
  ).toBeDefined();
  expect(
    panel.getByText("The rule \u201cEscalate\u201d ran Notify finance"),
  ).toBeDefined();
  expect(
    panel
      .getAllByRole("link", { name: "See the run" })
      .map((link) => link.getAttribute("href")),
  ).toEqual([
    "/library/agents/lib-sync?activeTab=runs&activeItem=run-3",
    "/library/agents/lib-remind?activeTab=runs&activeItem=run-9",
  ]);
  expect(
    panel.getByRole("link", { name: "See the chat" }).getAttribute("href"),
  ).toBe("/copilot?sessionId=chat-1");
  expect(
    panel.getByText(
      `A workflow changed memo from nothing to ${LONG_MEMO.slice(0, 200)}\u2026`,
    ),
  ).toBeDefined();
  expect(
    panel.getByRole("link", { name: "Open as a page" }).getAttribute("href"),
  ).toBe("/collections/invoices/rows/r1");

  const marker = panel.getByRole("button", {
    name: "Newer value for amount of INV-7, from Invoice intake",
  });
  expect(marker.textContent).toBe("Newer value");
  await userEvent.click(marker);
  await userEvent.click(
    await screen.findByRole("button", { name: "Use $3,500" }),
  );
  await waitFor(() => expect(writes).toHaveLength(1));
  expect(writes[0].url).toContain("/invoices/rows/r1/accept");
  expect(writes[0].body).toEqual({ fields: ["amount"], based_on: 4 });
  await waitFor(() =>
    expect(
      panel.queryByRole("button", { name: /^Newer value for amount/ }),
    ).toBeNull(),
  );
  expect(panel.getByText("$3,500")).toBeDefined();
});

test("only a change to a value looked up from a linked row says no rule ran on it", async () => {
  serve([]);
  server.use(
    http.get(`${API}/invoices/rows/r1`, () =>
      HttpResponse.json({
        row: INV7,
        related: [RELATED],
        notes: [],
        history: [
          {
            id: "h9",
            at: "2026-11-21T14:11:00Z",
            row_id: "r1",
            row_title: "INV-7",
            writer: "workflow:g1",
            kind: "changed",
            changes: { tier: { old: "Silver", new: "Gold" } },
            looked_up: true,
          },
          {
            id: "h8",
            at: "2026-11-21T14:10:00Z",
            row_id: "r1",
            row_title: "INV-7",
            writer: "workflow:g1",
            kind: "changed",
            changes: { total: { old: 300, new: 340 } },
          },
        ],
      }),
    ),
  );
  const panel = within(await openInvoice());

  const notes = await panel.findAllByText(
    "Rules don’t run on values looked up from a linked row.",
  );
  expect(
    panel.getByText("A workflow changed total from 300 to 340"),
  ).toBeDefined();
  expect(notes).toHaveLength(1);
  const entry = within(notes[0].closest("li") as HTMLElement);
  expect(
    entry.getByText("A workflow changed tier from Silver to Gold"),
  ).toBeDefined();
});

test("a time in the row view shows in the zone the collection carries", async () => {
  serve([]);
  const fields = [...INVOICES.fields, { name: "sent", type: "date" }];
  const row = {
    ...INV7,
    values: { ...INV7.values, sent: "2026-11-18T02:00:00Z" },
  };
  server.use(
    http.get(`${API}/invoices`, () =>
      HttpResponse.json({
        collection: { ...INVOICES, fields },
        limits: LIMITS,
        zone: "America/New_York",
      }),
    ),
    http.get(`${API}/invoices/rows/r1`, () =>
      HttpResponse.json({ row, related: [], notes: [], history: [] }),
    ),
    // The profile's zone is not the one the server reads edits in.
    http.get("/api/proxy/api/auth/user/timezone", () =>
      HttpResponse.json({ timezone: "Asia/Tokyo" }),
    ),
  );
  const panel = within(await openInvoice());

  expect(await panel.findByText("2026-11-17 21:00 EST")).toBeDefined();
});

test("keeping my value from the row view declines the newer one", async () => {
  const writes: Write[] = [];
  serve(writes);
  const panel = within(await openInvoice());

  await userEvent.click(
    await panel.findByRole("button", {
      name: "Newer value for amount of INV-7, from Invoice intake",
    }),
  );
  await userEvent.click(
    await screen.findByRole("button", { name: "Keep $340" }),
  );

  await waitFor(() => expect(writes).toHaveLength(1));
  expect(writes[0].url).toContain("/invoices/rows/r1/keep");
  expect(
    await screen.findByText("Kept $340 for amount of INV-7"),
  ).toBeDefined();
  await waitFor(() =>
    expect(
      panel.queryByRole("button", { name: /^Newer value for amount/ }),
    ).toBeNull(),
  );
});

test("notes are added and deleted, and a linking row is added already linked", async () => {
  const writes: Write[] = [];
  serve(writes);
  const panel = within(await openInvoice());

  expect(
    await panel.findByText("Asked the supplier for a credit note."),
  ).toBeDefined();
  expect(panel.getByText(/^Your expert ·/)).toBeDefined();
  await userEvent.type(
    panel.getByRole("textbox", { name: "New note" }),
    "Paid on the 3rd.",
  );
  await userEvent.click(panel.getByRole("button", { name: "Add note" }));
  expect(await panel.findByText("Paid on the 3rd.")).toBeDefined();
  expect(writes[0]).toMatchObject({
    method: "POST",
    body: { body: "Paid on the 3rd." },
  });
  expect(
    (panel.getByRole("textbox", { name: "New note" }) as HTMLTextAreaElement)
      .value,
  ).toBe("");

  await userEvent.click(
    panel.getAllByRole("button", { name: "Delete note" })[1],
  );
  await waitFor(() => expect(writes).toHaveLength(2));
  expect(writes[1].url).toContain("/invoices/rows/r1/notes/n1");
  await waitFor(() =>
    expect(
      panel.queryByText("Asked the supplier for a credit note."),
    ).toBeNull(),
  );

  expect(
    await panel.findByRole("button", { name: "Customs fee" }),
  ).toBeDefined();
  expect(panel.getByRole("button", { name: "Freight" })).toBeDefined();
  await userEvent.click(
    panel.getByRole("button", { name: "Add to Invoice lines" }),
  );
  await waitFor(() => expect(writes).toHaveLength(3));
  expect(writes[2]).toMatchObject({
    method: "POST",
    body: { values: { invoice: "r1" } },
  });
  expect(writes[2].url).toContain("/collections/lines/rows");
  await waitFor(() =>
    expect(
      panel.getByRole("link", { name: "Open as a page" }).getAttribute("href"),
    ).toBe("/collections/lines/rows/l9"),
  );
});

test("a text field edited in the row view takes the caret and saves when it loses focus", async () => {
  const writes: Write[] = [];
  serve(writes);
  server.use(
    http.patch(`${API}/invoices/rows/r1`, async ({ request }) => {
      writes.push({
        method: "PATCH",
        url: request.url,
        body: await request.json(),
      });
      return HttpResponse.json({ ...INV7, revision: 5 });
    }),
  );
  const panel = within(await openInvoice());

  await userEvent.click(
    await panel.findByRole("button", { name: "Edit memo of INV-7" }),
  );
  const memo = panel.getByRole("textbox", { name: "memo of INV-7" });
  expect(document.activeElement).toBe(memo);
  await userEvent.clear(memo);
  await userEvent.type(memo, "Paid in full");
  await userEvent.tab();

  await waitFor(() =>
    expect(writes.map((w) => w.body)).toEqual([
      { values: { memo: "Paid in full" }, based_on: 4 },
    ]),
  );
});

test("a field edit begun before the row changed is sent on the version it began on", async () => {
  const writes: Write[] = [];
  serve(writes);
  server.use(
    http.patch(`${API}/invoices/rows/r1`, async ({ request }) => {
      writes.push({
        method: "PATCH",
        url: request.url,
        body: await request.json(),
      });
      return HttpResponse.json({ ...INV7, revision: 6 });
    }),
  );
  const memo: TableColumn = { field: "memo", type: "text" };
  function Fields({ revision }: { revision: number }) {
    const rowWrites = useRowWrites("invoices");
    return (
      <RowFields
        collectionID="invoices"
        row={{ ...INV7, revision } as unknown as TableRow}
        columns={[memo]}
        title="INV-7"
        writes={rowWrites}
      />
    );
  }
  const { rerender } = render(<Fields revision={4} />);

  await userEvent.click(
    screen.getByRole("button", { name: "Edit memo of INV-7" }),
  );
  // A workflow's write lands while the field is open, and the row refetches.
  rerender(<Fields revision={5} />);
  const box = screen.getByRole("textbox", { name: "memo of INV-7" });
  await userEvent.clear(box);
  await userEvent.type(box, "Paid in full");
  await userEvent.tab();

  await waitFor(() =>
    expect(writes.map((w) => w.body)).toEqual([
      { values: { memo: "Paid in full" }, based_on: 4 },
    ]),
  );
});

test("Add stays busy until the row it added opens, so a second click adds nothing", async () => {
  const writes: Write[] = [];
  serve(writes);
  // The refresh after the add waits here until released, as a slow page would.
  const held: (() => void)[] = [];
  let released = false;
  let refreshing = () => {};
  const refreshStarted = new Promise<void>((started) => {
    refreshing = started;
  });
  server.use(
    http.get(`${API}/invoices/rows/r1/related`, async () => {
      if (writes.length && !released) {
        refreshing();
        await new Promise<void>((resolve) => held.push(resolve));
      }
      return HttpResponse.json({
        rows: [line("l1", "Customs fee")],
        total: 1,
      });
    }),
  );
  const panel = within(await openInvoice());
  const add = () => panel.getByRole("button", { name: "Add to Invoice lines" });

  try {
    await userEvent.click(
      await panel.findByRole("button", { name: "Add to Invoice lines" }),
    );
    await refreshStarted;
    // A person's second click comes after the first one's answer has drawn.
    await new Promise((resolve) => setTimeout(resolve, 50));
    await userEvent.click(add());
  } finally {
    released = true;
    held.forEach((release) => release());
  }

  await waitFor(() =>
    expect(
      panel.getByRole("link", { name: "Open as a page" }).getAttribute("href"),
    ).toBe("/collections/lines/rows/l9"),
  );
  expect(writes.map((write) => write.method)).toEqual(["POST"]);
});

test("a failed lookup of the rows linking here says so and can be retried", async () => {
  serve([]);
  let failing = true;
  server.use(
    http.get(`${API}/invoices/rows/r1/related`, () =>
      failing
        ? HttpResponse.json({ detail: "Lookup is down" }, { status: 500 })
        : HttpResponse.json({ rows: [line("l1", "Customs fee")], total: 1 }),
    ),
  );
  const panel = within(await openInvoice());

  const retry = await panel.findByRole("button", { name: /try again/i });
  failing = false;
  await userEvent.click(retry);

  expect(
    await panel.findByRole("button", { name: "Customs fee" }),
  ).toBeDefined();
});

test("the rows linking here show a placeholder while they load", async () => {
  serve([]);
  const held: (() => void)[] = [];
  let released = false;
  function release() {
    released = true;
    held.splice(0).forEach((resolve) => resolve());
  }
  const asked = new Promise<void>((started) => {
    server.use(
      http.get(`${API}/invoices/rows/r1/related`, async () => {
        started();
        if (!released) {
          await new Promise<void>((resolve) => held.push(resolve));
        }
        return HttpResponse.json({
          rows: [line("l1", "Customs fee")],
          total: 1,
        });
      }),
    );
  });

  // Opening the row starts the held request, so it is released however this ends.
  try {
    const panel = within(await openInvoice());
    await asked;
    const section = await panel.findByRole("region", {
      name: "Invoice lines linking here",
    });
    expect(section.querySelector('[data-slot="skeleton"]')).not.toBeNull();
    expect(within(section).queryAllByRole("listitem")).toHaveLength(0);
    release();
    expect(
      await panel.findByRole("button", { name: "Customs fee" }),
    ).toBeDefined();
  } finally {
    release();
  }
});

test("a note that fails to delete says the delete failed", async () => {
  serve([]);
  server.use(
    http.delete(`${API}/invoices/rows/r1/notes/:noteID`, () =>
      HttpResponse.json({ detail: "Notes are down" }, { status: 500 }),
    ),
  );
  const panel = within(await openInvoice());

  await userEvent.click(
    await panel.findByRole("button", { name: "Delete note" }),
  );

  await waitFor(() =>
    expect(toast).toHaveBeenCalledWith({
      title: "Couldn't delete the note",
      variant: "destructive",
    }),
  );
});

test("text typed while a note saves stays in the box", async () => {
  serve([]);
  let release = () => {};
  let done = false;
  const arrived = new Promise<void>((landed) => {
    server.use(
      http.post(`${API}/invoices/rows/r1/notes`, async () => {
        landed();
        if (!done) {
          await new Promise<void>((resolve) => {
            release = resolve;
          });
        }
        return HttpResponse.json({ ...NOTE, id: "n2", author: "user" });
      }),
    );
  });
  const panel = within(await openInvoice());
  const box = await panel.findByRole("textbox", { name: "New note" });

  try {
    await userEvent.type(box, "Paid.");
    await userEvent.click(panel.getByRole("button", { name: "Add note" }));
    await arrived;
    await userEvent.type(box, " Refund due.");
  } finally {
    done = true;
    release();
  }

  await waitFor(() =>
    expect(
      panel.getByRole("button", { name: "Add note" }).hasAttribute("disabled"),
    ).toBe(false),
  );
  expect((box as HTMLTextAreaElement).value).toBe("Paid. Refund due.");
});

test("a row that fails to load says so and can be retried, not that it is gone", async () => {
  serve([]);
  let failing = true;
  server.use(
    http.get(`${API}/invoices/rows/r1`, () =>
      failing
        ? HttpResponse.json({ detail: "Rows are down" }, { status: 500 })
        : HttpResponse.json({ row: INV7, related: [], notes: [], history: [] }),
    ),
  );
  const panel = within(await openInvoice());

  const retry = await panel.findByRole("button", { name: /try again/i });
  expect(
    panel.queryByText("This row is no longer in the collection."),
  ).toBeNull();
  failing = false;
  await userEvent.click(retry);

  expect(await panel.findByRole("heading", { name: "INV-7" })).toBeDefined();
});
