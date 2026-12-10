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
import { beforeEach, expect, test, vi } from "vitest";
import CollectionViewPage from "../[id]/page";

const mockToast = vi.hoisted(() => vi.fn());
const params = vi.hoisted(() => ({ search: "" }));

vi.mock("@/components/molecules/Toast/use-toast", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("@/components/molecules/Toast/use-toast")
  >()),
  useToast: () => ({ toast: mockToast, dismiss: vi.fn() }),
}));

vi.mock("next/navigation", async (importOriginal) => ({
  ...(await importOriginal<typeof import("next/navigation")>()),
  useParams: () => ({ id: "col-1" }),
  usePathname: () => "/collections/col-1",
  useRouter: () => ({ push: vi.fn(), replace: vi.fn(), refresh: vi.fn() }),
  useSearchParams: () => new URLSearchParams(params.search),
}));

vi.mock("@/services/feature-flags/use-get-flag", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("@/services/feature-flags/use-get-flag")
  >()),
  useGetFlag: (flag: string) => flag === "collections" || flag === "pages",
  useFlagStatus: (flag: string) => ({
    enabled: flag === "collections" || flag === "pages",
    ready: true,
    answered: true,
  }),
}));

const BASE = "/api/proxy/api/collections/col-1";
const COLLECTION = {
  id: "col-1",
  name: "Invoices",
  fields: [
    { name: "invoice", type: "text" },
    { name: "status", type: "select", options: ["Open", "Paid"] },
    { name: "amount", type: "number" },
  ],
  key_field: "invoice",
  revision: 2,
  row_count: 2,
  updated_at: "2026-11-30T12:00:00Z",
};

function row(id: string, values: Record<string, unknown>) {
  return {
    id,
    values,
    pending: {},
    manual_fields: [],
    written_by: "otto",
    revision: 1,
    created_at: "2026-11-30T09:00:00Z",
    updated_at: "2026-11-30T09:00:00Z",
  };
}

const OKO = row("r1", { invoice: "INV-1", status: "Open", amount: 1200 });
const LUMEN = row("r2", { invoice: "INV-2", status: "Paid", amount: 340 });

interface Sent {
  method: string;
  path: string;
  body: unknown;
  where: string | null;
}

let sent: Sent[] = [];

beforeEach(() => {
  sent = [];
  mockToast.mockReset();
  params.search = "";
});

async function note(request: Request) {
  const url = new URL(request.url);
  const body = request.method === "GET" ? null : await request.json();
  sent.push({
    method: request.method,
    path: url.pathname.replace("/api/proxy/api/collections/col-1", ""),
    body,
    where: url.searchParams.get("where"),
  });
}

interface Served {
  fill?: unknown;
  views?: unknown[];
  pages?: { id: string; title: string }[];
}

function serve({ fill, views = [], pages = [] }: Served = {}) {
  server.use(
    http.get(BASE, () =>
      HttpResponse.json({ collection: COLLECTION, limits: null }),
    ),
    http.get(`${BASE}/rows`, async ({ request }) => {
      await note(request);
      return HttpResponse.json({ rows: [OKO, LUMEN], total: 2, waiting: 0 });
    }),
    http.get(`${BASE}/views`, () => HttpResponse.json(views)),
    http.put(`${BASE}/views/:viewID`, async ({ request, params }) => {
      await note(request);
      const body = (sent.at(-1)?.body ?? {}) as Record<string, unknown>;
      return HttpResponse.json({ id: params.viewID, ...body });
    }),
    http.post(`${BASE}/views`, async ({ request }) => {
      await note(request);
      const body = (sent.at(-1)?.body ?? {}) as Record<string, unknown>;
      return HttpResponse.json({ id: "v1", ...body });
    }),
    http.post(`${BASE}/views/resolve`, async ({ request }) => {
      await note(request);
      return HttpResponse.json({
        kind: "collection_board",
        index: 0,
        collection_id: "col-1",
        collection_name: "Invoices",
        group_by: "status",
        card_title: { field: "invoice", type: "text" },
        card_fields: [],
        columns: [
          { option: "Open", rows: [OKO], total: 1 },
          { option: "Paid", rows: [LUMEN], total: 1 },
        ],
        read_only: false,
      });
    }),
    http.post(`${BASE}/views/add-to-page`, async ({ request }) => {
      await note(request);
      return HttpResponse.json({
        id: "page-9",
        title: "Invoices",
        sections: [],
      });
    }),
    http.post(`${BASE}/filter-from-text`, async ({ request }) => {
      await note(request);
      return fill === undefined
        ? HttpResponse.json({ detail: "down" }, { status: 503 })
        : HttpResponse.json(fill);
    }),
    http.post(`${BASE}/rows/set`, async ({ request }) => {
      await note(request);
      return HttpResponse.json({ changed: 2 });
    }),
    http.post(`${BASE}/rows/delete`, async ({ request }) => {
      await note(request);
      return HttpResponse.json({ deleted: 2 });
    }),
    http.get("/api/proxy/api/pages", () => HttpResponse.json({ pages })),
  );
}

function lastRowsWhere() {
  const reads = sent.filter((s) => s.path === "/rows" && s.where);
  return reads.length ? JSON.parse(reads.at(-1)!.where!) : null;
}

async function choose(combobox: string, option: string) {
  fireEvent.click(screen.getByRole("combobox", { name: combobox }));
  fireEvent.click(await screen.findByRole("option", { name: option }));
}

test("a filter built with + Filter reads as a sentence and narrows the rows", async () => {
  serve();
  render(<CollectionViewPage />);
  await screen.findByText("INV-1");

  await userEvent.click(screen.getByRole("button", { name: "+ Filter" }));
  await choose("Field", "amount");
  await choose("Condition", "is more than");
  await userEvent.type(screen.getByLabelText("Value"), "1000");
  await userEvent.click(screen.getByRole("button", { name: "Add filter" }));

  expect(
    await screen.findByRole("button", {
      name: "Remove filter: amount is more than 1,000",
    }),
  ).toBeDefined();
  await waitFor(() =>
    expect(lastRowsWhere()?.conditions).toEqual([
      { field: "amount", op: "gt", value: 1000 },
    ]),
  );
});

function filterLink(conditions: unknown) {
  return `filter=${encodeURIComponent(JSON.stringify(conditions))}`;
}

test("a number's link opens the collection with the chips that counted it", async () => {
  params.search = filterLink([
    { field: "status", op: "is", value: "Paid" },
    { field: "amount", op: "gt", value: 1000 },
  ]);
  serve();
  const { rerender } = render(<CollectionViewPage />);

  expect(
    await screen.findByRole("button", {
      name: "Remove filter: status is Paid",
    }),
  ).toBeDefined();
  expect(
    screen.getByRole("button", {
      name: "Remove filter: amount is more than 1,000",
    }),
  ).toBeDefined();
  await waitFor(() =>
    expect(lastRowsWhere()?.conditions).toEqual([
      { field: "status", op: "is", value: "Paid" },
      { field: "amount", op: "gt", value: 1000 },
    ]),
  );
  expect(screen.getByRole("button", { name: "Save as view" })).toBeDefined();

  // A bar on this page's own chart links back here with other chips.
  params.search = filterLink([{ field: "status", op: "empty" }]);
  rerender(<CollectionViewPage />);
  expect(
    await screen.findByRole("button", {
      name: "Remove filter: status is empty",
    }),
  ).toBeDefined();
  expect(
    screen.queryByRole("button", { name: "Remove filter: status is Paid" }),
  ).toBeNull();
});

test("a filter link that isn't one opens every row", async () => {
  params.search = "filter=not-json";
  serve();
  render(<CollectionViewPage />);

  await screen.findByText("INV-1");
  expect(screen.queryByRole("button", { name: /^Remove filter/ })).toBeNull();
  expect(screen.queryByRole("button", { name: "Save as view" })).toBeNull();
});

test("written by is offered with who wrote the rows", async () => {
  serve();
  render(<CollectionViewPage />);
  await screen.findByText("INV-1");

  await userEvent.click(screen.getByRole("button", { name: "+ Filter" }));
  await choose("Field", "Written by");
  await choose("Value", "Otto");
  await userEvent.click(screen.getByRole("button", { name: "Add filter" }));

  expect(
    await screen.findByRole("button", {
      name: "Remove filter: written by Otto",
    }),
  ).toBeDefined();
});

test("Otto fills the chips from a sentence and says what it left out", async () => {
  serve({
    fill: {
      conditions: [{ field: "status", op: "is", value: "Open" }],
      sort: null,
      left_out: ["or Lumen Lease"],
    },
  });
  render(<CollectionViewPage />);
  await screen.findByText("INV-1");

  await userEvent.type(
    screen.getByLabelText("Describe the rows you want"),
    "open ones from Oko or Lumen Lease",
  );
  await userEvent.click(screen.getByRole("button", { name: "Fill" }));

  expect(
    await screen.findByRole("button", {
      name: "Remove filter: status is Open",
    }),
  ).toBeDefined();
  expect(
    screen.getByText(
      "Otto left out what the filters can’t say: or Lumen Lease",
    ),
  ).toBeDefined();
  expect(sent.find((s) => s.path === "/filter-from-text")?.body).toEqual({
    text: "open ones from Oko or Lumen Lease",
  });
});

test("a fill Otto can't answer says so and leaves the filters alone", async () => {
  serve();
  render(<CollectionViewPage />);
  await screen.findByText("INV-1");

  await userEvent.type(
    screen.getByLabelText("Describe the rows you want"),
    "open ones",
  );
  await userEvent.click(screen.getByRole("button", { name: "Fill" }));

  await waitFor(() =>
    expect(mockToast).toHaveBeenCalledWith(
      expect.objectContaining({
        title: "Otto couldn't fill the filters just now",
      }),
    ),
  );
  expect(screen.queryByRole("button", { name: /^Remove filter/ })).toBeNull();
});

test("hidden fields leave the table and are saved with the view", async () => {
  serve();
  render(<CollectionViewPage />);
  await screen.findByText("INV-1");

  await userEvent.click(screen.getByRole("button", { name: "Fields" }));
  await userEvent.click(screen.getByRole("checkbox", { name: "amount" }));
  await waitFor(() =>
    expect(screen.queryByRole("columnheader", { name: /^amount/ })).toBeNull(),
  );
  await userEvent.keyboard("{Escape}");
  await userEvent.click(screen.getByRole("button", { name: "Save as view" }));
  await userEvent.type(screen.getByLabelText("View name"), "No amounts");
  await userEvent.click(screen.getByRole("button", { name: "Save" }));

  await waitFor(() =>
    expect(sent.find((s) => s.path === "/views")?.body).toMatchObject({
      name: "No amounts",
      hidden: ["amount"],
    }),
  );
});

test("ticked rows get one field set, then are deleted after asking", async () => {
  serve();
  render(<CollectionViewPage />);
  await screen.findByText("INV-1");

  await userEvent.click(
    screen.getByRole("checkbox", { name: "Select all rows shown" }),
  );
  const bar = within(
    await screen.findByRole("region", { name: "Selected rows" }),
  );
  expect(bar.getByText("2 rows selected")).toBeDefined();
  await userEvent.click(bar.getByRole("button", { name: "Set a field…" }));
  fireEvent.click(screen.getByRole("combobox", { name: "Field" }));
  await screen.findByRole("option", { name: "amount" });
  expect(screen.queryByRole("option", { name: "invoice" })).toBeNull();
  fireEvent.click(screen.getByRole("option", { name: "status" }));
  await choose("Value", "Paid");
  await userEvent.click(screen.getByRole("button", { name: "Set on 2 rows" }));
  await waitFor(() =>
    expect(sent.find((s) => s.path === "/rows/set")?.body).toEqual({
      row_ids: ["r1", "r2"],
      field: "status",
      value: "Paid",
    }),
  );

  await userEvent.click(screen.getByRole("checkbox", { name: "Select INV-1" }));
  expect(
    screen
      .getByRole("checkbox", { name: "Select all rows shown" })
      .getAttribute("aria-checked"),
  ).toBe("false");
  await userEvent.click(
    within(
      await screen.findByRole("region", { name: "Selected rows" }),
    ).getByRole("button", { name: "Delete" }),
  );
  await userEvent.click(
    await screen.findByRole("button", { name: "Delete 1 row" }),
  );
  await waitFor(() =>
    expect(sent.find((s) => s.path === "/rows/delete")?.body).toEqual({
      row_ids: ["r1"],
    }),
  );
});

test("a board view is drawn from the page's own board", async () => {
  serve();
  render(<CollectionViewPage />);
  await screen.findByText("INV-1");

  await userEvent.click(screen.getByRole("button", { name: "Board" }));

  await waitFor(() =>
    expect(sent.find((s) => s.path === "/views/resolve")?.body).toMatchObject({
      view: { kind: "board", group_by: "status" },
    }),
  );
  expect(await screen.findByText("INV-2")).toBeDefined();
  expect(screen.queryByRole("columnheader", { name: /^invoice/ })).toBeNull();
});

test("the view goes on a new page, with a link to it", async () => {
  serve();
  render(<CollectionViewPage />);
  await screen.findByText("INV-1");

  await userEvent.click(
    screen.getByRole("button", { name: "All rows actions" }),
  );
  await userEvent.click(
    await screen.findByRole("menuitem", { name: "Add to a page" }),
  );
  await userEvent.click(await screen.findByRole("button", { name: "Add" }));

  expect(
    await screen.findByRole("link", { name: "Open the page" }),
  ).toBeDefined();
  expect(sent.find((s) => s.path === "/views/add-to-page")?.body).toMatchObject(
    {
      view: { name: "Invoices", kind: "table" },
      page_id: null,
    },
  );
});

const UNPAID = {
  id: "v1",
  name: "Unpaid",
  kind: "table",
  conditions: [{ field: "status", op: "is", value: "Open" }],
  sort: null,
  hidden: [],
};

test("a saved view opens with its filters, and Update saves what changed", async () => {
  serve({ views: [UNPAID] });
  render(<CollectionViewPage />);
  await screen.findByText("INV-1");

  await userEvent.click(await screen.findByRole("button", { name: "Unpaid" }));
  await waitFor(() =>
    expect(lastRowsWhere()?.conditions).toEqual(UNPAID.conditions),
  );
  expect(screen.queryByRole("button", { name: "Update Unpaid" })).toBeNull();
  await userEvent.click(
    screen.getByRole("button", { name: "Remove filter: status is Open" }),
  );
  await userEvent.click(
    await screen.findByRole("button", { name: "Update Unpaid" }),
  );

  await waitFor(() =>
    expect(sent.find((s) => s.path === "/views/v1")).toMatchObject({
      method: "PUT",
      body: { name: "Unpaid", conditions: [] },
    }),
  );
});

test("ticked rows are let go when the filter changes", async () => {
  serve({
    fill: {
      conditions: [{ field: "status", op: "is", value: "Open" }],
      sort: null,
      left_out: [],
    },
  });
  render(<CollectionViewPage />);
  await screen.findByText("INV-1");

  await userEvent.click(screen.getByRole("checkbox", { name: "Select INV-1" }));
  expect(
    await screen.findByRole("region", { name: "Selected rows" }),
  ).toBeDefined();
  await userEvent.type(
    screen.getByLabelText("Describe the rows you want"),
    "open ones",
  );
  await userEvent.click(screen.getByRole("button", { name: "Fill" }));

  await screen.findByRole("button", { name: "Remove filter: status is Open" });
  await waitFor(() =>
    expect(screen.queryByRole("region", { name: "Selected rows" })).toBeNull(),
  );
});

test("the view goes on a page you already have", async () => {
  serve({ pages: [{ id: "page-3", title: "Month end" }] });
  render(<CollectionViewPage />);
  await screen.findByText("INV-1");

  await userEvent.click(
    screen.getByRole("button", { name: "All rows actions" }),
  );
  await userEvent.click(
    await screen.findByRole("menuitem", { name: "Add to a page" }),
  );
  await userEvent.click(
    await screen.findByRole("radio", { name: "Month end" }),
  );
  await userEvent.click(screen.getByRole("button", { name: "Add" }));

  await screen.findByRole("link", { name: "Open the page" });
  expect(sent.find((s) => s.path === "/views/add-to-page")?.body).toMatchObject(
    { page_id: "page-3" },
  );
});
