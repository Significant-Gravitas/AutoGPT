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
import { RunCollectionRows } from "../components/RunCollectionRows/RunCollectionRows";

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
  deleted_rows: 1,
  updated_at: "2026-11-21T12:00:00Z",
};
const INV7 = {
  id: "r1",
  key: "INV-7",
  values: { invoice: "INV-7", amount: 340, memo: "Checked" },
  pending: {},
  manual_fields: ["memo"],
  written_by: "workflow:g1",
  revision: 4,
  created_at: "2026-11-21T09:00:00Z",
  updated_at: "2026-11-21T14:02:00Z",
};
const CHANGED = {
  id: "c2",
  at: "2026-11-21T14:02:00Z",
  row_id: "r1",
  row_title: "INV-7",
  writer: "workflow:g1",
  kind: "changed",
  changes: {
    amount: { old: 3400, new: 340 },
    memo: { old: null, new: "Typo?" },
  },
  run_id: "run-3",
  library_agent_id: "lib-sync",
  can_put_back: ["amount"],
  restorable: false,
  row_gone: false,
};
const HISTORY = [
  {
    id: "c3",
    at: "2026-11-21T15:00:00Z",
    row_id: "r9",
    row_title: "INV-9",
    writer: "otto",
    kind: "deleted",
    changes: {},
    can_put_back: [],
    restorable: true,
    row_gone: true,
  },
  CHANGED,
  {
    id: "c1",
    at: "2026-11-21T09:00:00Z",
    row_id: "r1",
    row_title: "INV-7",
    writer: "workflow:g1",
    kind: "created",
    changes: {},
    can_put_back: [],
    restorable: false,
    row_gone: false,
  },
];
const WRITERS = [
  { writer: "otto", label: "Otto" },
  { writer: "workflow:g1", label: "Ledger sync" },
];
const KEPT = {
  id: "r9",
  title: "INV-9",
  deleted_at: "2026-11-21T15:00:00Z",
  deleted_by: "otto",
  values: { invoice: "INV-9", amount: 90 },
  with_rows: 2,
  expires_at: "2026-12-21T15:00:00Z",
};

interface Write {
  method: string;
  path: string;
}

function serve(writes: Write[]) {
  function record(method: string, request: Request) {
    writes.push({ method, path: new URL(request.url).pathname });
  }
  server.use(
    http.get(`${API}/invoices`, () =>
      HttpResponse.json({ collection: INVOICES, limits: LIMITS }),
    ),
    http.get(`${API}/invoices/rows`, () =>
      HttpResponse.json({ rows: [INV7], total: 1 }),
    ),
    http.get(`${API}/invoices/rules`, () => HttpResponse.json([])),
    http.get(`${API}/invoices/history`, ({ request }) => {
      const writer = new URL(request.url).searchParams.get("writer");
      const changes = writer
        ? HISTORY.filter((c) => c.writer === writer)
        : HISTORY;
      return HttpResponse.json({ changes, writers: WRITERS });
    }),
    http.get(`${API}/invoices/trash`, () =>
      HttpResponse.json({ rows: [KEPT], total: 1 }),
    ),
    http.get(`${API}/invoices/rows/r1`, () =>
      HttpResponse.json({
        row: INV7,
        related: [],
        notes: [],
        history: [CHANGED],
      }),
    ),
    http.post(`${API}/invoices/history/:changeID/put-back`, ({ request }) => {
      record("POST", request);
      return HttpResponse.json({
        row: { ...INV7, values: { ...INV7.values, amount: 3400 } },
        put_back: ["amount"],
        skipped: ["memo"],
      });
    }),
    http.post(`${API}/invoices/trash/:rowID/restore`, ({ request }) => {
      record("POST", request);
      return HttpResponse.json({
        row_id: "r9",
        title: "INV-9",
        restored: 3,
        relinked: 1,
      });
    }),
    http.delete(`${API}/invoices/trash/:rowID`, ({ request }) => {
      record("DELETE", request);
      return new HttpResponse(null, { status: 204 });
    }),
  );
}

test("the history names who changed what, puts a change back and restores a deletion", async () => {
  const writes: Write[] = [];
  serve(writes);
  render(<CollectionViewPage />);
  const history = within(
    await screen.findByRole("region", { name: "History" }),
  );

  expect(
    await history.findByText("Ledger sync changed amount from $3,400 to $340"),
  ).toBeDefined();
  expect(history.getByText("Otto deleted INV-9")).toBeDefined();
  expect(
    history
      .getAllByRole("link", { name: "INV-7" })
      .map((link) => link.getAttribute("href")),
  ).toEqual(["/collections/invoices/rows/r1", "/collections/invoices/rows/r1"]);
  expect(history.queryByRole("link", { name: "INV-9" })).toBeNull();
  expect(
    history.getByRole("link", { name: "See the run" }).getAttribute("href"),
  ).toBe("/library/agents/lib-sync?activeTab=runs&activeItem=run-3");

  await userEvent.click(history.getByRole("button", { name: "Put it back" }));
  await waitFor(() =>
    expect(toast).toHaveBeenCalledWith({
      title: "Put back amount",
      description: "memo changed since, so it stays as it is.",
    }),
  );
  await userEvent.click(history.getByRole("button", { name: "Restore" }));
  await waitFor(() =>
    expect(toast).toHaveBeenCalledWith({
      title: "Restored INV-9",
      description: "With 2 rows that went with it and 1 link to it.",
    }),
  );
  expect(writes).toEqual([
    {
      method: "POST",
      path: "/api/proxy/api/collections/invoices/history/c2/put-back",
    },
    {
      method: "POST",
      path: "/api/proxy/api/collections/invoices/trash/r9/restore",
    },
  ]);
});

test("a history that fails to load says so rather than that nothing changed", async () => {
  serve([]);
  let failing = true;
  server.use(
    http.get(`${API}/invoices/history`, () =>
      failing
        ? HttpResponse.json({ detail: "Database unavailable" }, { status: 500 })
        : HttpResponse.json({ changes: HISTORY, writers: WRITERS }),
    ),
  );
  render(<CollectionViewPage />);
  const history = within(
    await screen.findByRole("region", { name: "History" }),
  );

  expect(
    await history.findByText(/error when retrieving this collection's history/),
  ).toBeDefined();
  expect(history.queryByText("Nothing has changed yet.")).toBeNull();
  failing = false;
  await userEvent.click(history.getByRole("button", { name: "Try Again" }));

  expect(await history.findByText("Otto deleted INV-9")).toBeDefined();
});

test("the history shows one writer's changes when filtered", async () => {
  serve([]);
  render(<CollectionViewPage />);
  const history = within(
    await screen.findByRole("region", { name: "History" }),
  );
  await history.findByText("Otto deleted INV-9");

  fireEvent.click(history.getByRole("combobox", { name: "Changes by" }));
  fireEvent.click(await screen.findByRole("option", { name: "Ledger sync" }));

  expect(await history.findByText("Ledger sync added INV-7")).toBeDefined();
  expect(history.queryByText("Otto deleted INV-9")).toBeNull();
});

test("only a change to a value looked up from a linked row says no rule ran on it", async () => {
  serve([]);
  const lookedUp = {
    ...CHANGED,
    id: "c4",
    at: "2026-11-21T16:00:00Z",
    changes: { tier: { old: "Silver", new: "Gold" } },
    run_id: null,
    library_agent_id: null,
    can_put_back: [],
    looked_up: true,
  };
  server.use(
    http.get(`${API}/invoices/history`, () =>
      HttpResponse.json({ changes: [lookedUp, CHANGED], writers: WRITERS }),
    ),
  );
  render(<CollectionViewPage />);
  const history = within(
    await screen.findByRole("region", { name: "History" }),
  );

  const notes = await history.findAllByText(
    "Rules don’t run on values looked up from a linked row.",
  );
  expect(
    history.getByText("Ledger sync changed amount from $3,400 to $340"),
  ).toBeDefined();
  expect(notes).toHaveLength(1);
  const entry = within(notes[0].closest("li") as HTMLElement);
  expect(
    entry.getByText("Ledger sync changed tier from Silver to Gold"),
  ).toBeDefined();
});

test("a deleted row is restored or deleted for good from the deleted rows", async () => {
  const writes: Write[] = [];
  serve(writes);
  render(<CollectionViewPage />);
  const kept = within(
    await screen.findByRole("region", { name: "Deleted rows" }),
  );

  expect(await kept.findByText("INV-9")).toBeDefined();
  expect(
    kept.getByText(
      /Otto deleted it .*, with 2 rows that belonged to it\. Kept until Dec 21\./,
    ),
  ).toBeDefined();
  await userEvent.click(kept.getByRole("button", { name: "Restore INV-9" }));
  await waitFor(() => expect(writes).toHaveLength(1));
  const forget = kept.getByRole("button", { name: "Delete INV-9 for good" });
  await waitFor(() => expect(forget.hasAttribute("disabled")).toBe(false));

  await userEvent.click(forget);
  const dialog = within(await screen.findByRole("dialog"));
  expect(
    dialog.getByText(
      /The 2 rows that belonged to it, and their notes and history, go with it/,
    ),
  ).toBeDefined();
  await userEvent.click(
    dialog.getByRole("button", { name: "Delete for good" }),
  );

  await waitFor(() =>
    expect(toast).toHaveBeenCalledWith({ title: "Deleted INV-9 for good" }),
  );
  expect(writes).toEqual([
    {
      method: "POST",
      path: "/api/proxy/api/collections/invoices/trash/r9/restore",
    },
    { method: "DELETE", path: "/api/proxy/api/collections/invoices/trash/r9" },
  ]);
});

test("a row's own history puts a change back", async () => {
  const writes: Write[] = [];
  serve(writes);
  render(<CollectionViewPage />);
  await userEvent.click(
    await screen.findByRole("button", { name: "Open INV-7" }),
  );
  const panel = within(await screen.findByRole("dialog"));

  await userEvent.click(
    await panel.findByRole("button", { name: "Put it back" }),
  );

  await waitFor(() =>
    expect(writes).toEqual([
      {
        method: "POST",
        path: "/api/proxy/api/collections/invoices/history/c2/put-back",
      },
    ]),
  );
});

test("a row's own history sends one put back at a time", async () => {
  const writes: Write[] = [];
  serve(writes);
  let answer = () => {};
  server.use(
    http.post(
      `${API}/invoices/history/:changeID/put-back`,
      async ({ request }) => {
        writes.push({ method: "POST", path: new URL(request.url).pathname });
        await new Promise<void>((resolve) => {
          answer = resolve;
        });
        return HttpResponse.json({ row: INV7, put_back: ["amount"] });
      },
    ),
  );
  render(<CollectionViewPage />);
  await userEvent.click(
    await screen.findByRole("button", { name: "Open INV-7" }),
  );
  const panel = within(await screen.findByRole("dialog"));
  const putBack = await panel.findByRole("button", { name: "Put it back" });
  // The row's refresh after the put back is held too, and the button waits for it;
  // one release frees every refresh, one that starts after it too.
  let refreshing = false;
  let release = () => {};
  const released = new Promise<void>((resolve) => {
    release = resolve;
  });
  server.use(
    http.get(`${API}/invoices/rows/r1`, async () => {
      refreshing = true;
      await released;
      return HttpResponse.json({
        row: INV7,
        related: [],
        notes: [],
        history: [CHANGED],
      });
    }),
  );

  try {
    await userEvent.click(putBack);
    await waitFor(() => expect(writes).toHaveLength(1));
    await waitFor(() => expect(putBack.hasAttribute("disabled")).toBe(true));
    await userEvent.click(putBack);
    answer();
    await waitFor(() => expect(refreshing).toBe(true));
    expect(putBack.hasAttribute("disabled")).toBe(true);
  } finally {
    answer();
    release();
  }

  await waitFor(() => expect(putBack.hasAttribute("disabled")).toBe(false));
  expect(writes).toHaveLength(1);
});

test("a run's page lists the rows it wrote and undoes them", async () => {
  const undone: string[] = [];
  server.use(
    http.get(`${API}/runs/run-3/rows`, () =>
      HttpResponse.json({
        rows: [
          {
            collection_id: "invoices",
            collection_name: "Invoices",
            row_id: "r1",
            row_title: "INV-7",
            did: "changed",
            fields: ["amount"],
            undoable: true,
          },
          {
            collection_id: "invoices",
            collection_name: "Invoices",
            row_id: "r9",
            row_title: "INV-9",
            did: "deleted",
            fields: [],
            undoable: true,
            row_gone: true,
          },
          {
            collection_id: "invoices",
            collection_name: "Invoices",
            row_id: "r2",
            row_title: "INV-8",
            did: "added",
            fields: [],
            undoable: false,
            changed_since: true,
          },
        ],
        total: 3,
        undoable: 2,
      }),
    ),
    http.post(`${API}/runs/run-3/undo`, ({ request }) => {
      undone.push(new URL(request.url).pathname);
      return HttpResponse.json({ put_back: 1, restored: 1, skipped: 1 });
    }),
  );
  render(<RunCollectionRows runID="run-3" />);
  const card = within(
    await screen.findByRole("region", {
      name: "Collection rows this run wrote",
    }),
  );

  expect(card.getByRole("link", { name: "INV-7" }).getAttribute("href")).toBe(
    "/collections/invoices/rows/r1",
  );
  expect(card.queryByRole("link", { name: "INV-9" })).toBeNull();
  expect(card.getByText("in Invoices · Changed amount")).toBeDefined();
  expect(card.getByText("in Invoices · Added · changed since")).toBeDefined();

  await userEvent.click(card.getByRole("button", { name: "Undo this run" }));
  const dialog = within(await screen.findByRole("dialog"));
  expect(
    dialog.getByText(/^2 of 3 rows go back to how they were/),
  ).toBeDefined();
  await userEvent.click(dialog.getByRole("button", { name: "Undo" }));

  await waitFor(() =>
    expect(toast).toHaveBeenCalledWith({
      title: "Undid the run",
      description:
        "Put back 1 row it changed, restored 1 row it deleted. 1 row couldn't be undone, so it stays as it is.",
    }),
  );
  expect(undone).toEqual(["/api/proxy/api/collections/runs/run-3/undo"]);
});

test("a run that wrote no collection rows shows nothing", async () => {
  let asked = 0;
  server.use(
    http.get(`${API}/runs/run-4/rows`, () => {
      asked += 1;
      return HttpResponse.json({ rows: [], total: 0, undoable: 0 });
    }),
  );
  const { container } = render(<RunCollectionRows runID="run-4" />);

  await waitFor(() => expect(asked).toBe(1));
  expect(container.textContent).toBe("");
});
