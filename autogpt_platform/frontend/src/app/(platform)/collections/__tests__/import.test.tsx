import { TEST_BACKEND_BASE_URL } from "@/app/(platform)/copilot/__tests__/sse-helpers";
import { FieldType } from "@/app/api/__generated__/models/fieldType";
import { server } from "@/mocks/mock-server";
import {
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import { QueryClient } from "@tanstack/react-query";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { beforeEach, expect, test, vi } from "vitest";
import { LatestResultSection } from "../../pages/components/Page/components/LatestResultSection";
import { ImportCSV } from "../components/ImportCSV/ImportCSV";
import { changedTypes } from "../components/ImportCSV/helpers";
import { KeepTable } from "../components/KeepTable/KeepTable";

const toast = vi.hoisted(() => vi.fn());
const push = vi.hoisted(() => vi.fn());
const flags = vi.hoisted(() => ({ collections: true }));

vi.mock("@/components/molecules/Toast/use-toast", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("@/components/molecules/Toast/use-toast")
  >()),
  useToast: () => ({ toast, dismiss: vi.fn() }),
}));

vi.mock("next/navigation", async (importOriginal) => ({
  ...(await importOriginal<typeof import("next/navigation")>()),
  useRouter: () => ({ push, replace: vi.fn(), refresh: vi.fn() }),
  usePathname: () => "/pages",
  useSearchParams: () => new URLSearchParams(),
}));

vi.mock("@/services/feature-flags/use-get-flag", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("@/services/feature-flags/use-get-flag")
  >()),
  useGetFlag: (flag: string) => flag === "collections" && flags.collections,
}));

vi.mock("@/lib/auth/actions", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/lib/auth/actions")>()),
  getWebSocketToken: async () => ({ token: "test-token" }),
}));

vi.mock("@/services/environment", async (importActual) => {
  const actual = await importActual<typeof import("@/services/environment")>();
  return {
    ...actual,
    environment: {
      ...actual.environment,
      getAGPTServerBaseUrl: () => TEST_BACKEND_BASE_URL,
    },
  };
});

const API = "/api/proxy/api";
// The preview and the import go straight to the backend.
const BACKEND = `${TEST_BACKEND_BASE_URL}/api`;
const FILE = "invoice,supplier,amount\nINV-1,Oko,$40\nINV-2,Oko,$15\n";
const CREATED = {
  id: "c-new",
  name: "invoices",
  fields: [],
  key_field: "invoice",
  revision: 1,
  row_count: 2,
  updated_at: "2026-11-30T12:00:00Z",
};

beforeEach(() => {
  flags.collections = true;
  toast.mockClear();
  push.mockClear();
});

function previewOf(collectionID: string | null) {
  return {
    columns: [
      {
        name: "invoice",
        type: "text",
        options: [],
        field: collectionID ? "invoice" : null,
      },
      { name: "supplier", type: "text", options: [], field: null },
      { name: "amount", type: "number", unit: "$", options: [], field: null },
      { name: "paid", type: "text", options: [], field: null },
    ],
    rows: [
      {
        invoice: "INV-1",
        supplier: "Oko",
        amount: "$40",
        paid: "2026-11-30T12:00:00Z",
      },
      { invoice: "INV-2", supplier: "Oko", amount: "$15", paid: "" },
    ],
    total: 2,
    key_candidates: ["invoice", "amount"],
    key_types: ["text", "number", "text.url", "text.email", "text.phone"],
    key_field: collectionID ? "invoice" : null,
  };
}

function serveImport(
  sent: { previewFor?: string | null; settings?: unknown },
  result: { held?: number } = {},
) {
  server.use(
    http.post(`${BACKEND}/collections/import/preview`, async ({ request }) => {
      const form = await request.formData();
      sent.previewFor = (form.get("collection_id") as string | null) ?? null;
      return HttpResponse.json(previewOf(sent.previewFor));
    }),
    http.post(`${BACKEND}/collections/import`, async ({ request }) => {
      const form = await request.formData();
      sent.settings = JSON.parse(String(form.get("settings")));
      return HttpResponse.json({
        collection: CREATED,
        added: 1,
        updated: 1,
        held: 0,
        skipped: 1,
        skipped_rows: [{ line: 4, reason: "It has no invoice" }],
        ...result,
      });
    }),
  );
}

async function chooseFile() {
  await userEvent.upload(
    screen.getByLabelText("Choose a CSV file"),
    new File([FILE], "invoices.csv", { type: "text/csv" }),
  );
  return await screen.findByRole("dialog");
}

test("a file becomes a new collection with the types and key the person picked", async () => {
  const sent: { previewFor?: string | null; settings?: unknown } = {};
  serveImport(sent);
  render(<ImportCSV />);

  const dialog = await chooseFile();
  await within(dialog).findByText("invoices.csv: 2 rows.");
  expect(within(dialog).getByText("2026-11-30T12:00:00Z")).toBeTruthy();
  expect(sent.previewFor).toBeNull();
  await userEvent.click(within(dialog).getByLabelText("Type of supplier"));
  expect(
    (await screen.findAllByRole("option")).map((option) => option.textContent),
  ).toEqual([
    "Text",
    "Number",
    "Date",
    "Select",
    "Checkbox",
    "Web address",
    "Email",
    "Phone",
  ]);
  await userEvent.click(await screen.findByRole("option", { name: "Select" }));
  await userEvent.click(within(dialog).getByLabelText("Each row is named by"));
  await userEvent.click(await screen.findByRole("option", { name: "invoice" }));
  await userEvent.click(
    within(dialog).getByRole("button", { name: "Import 2 rows" }),
  );

  await waitFor(() => expect(push).toHaveBeenCalledWith("/collections/c-new"));
  expect(sent.settings).toEqual({
    name: "invoices",
    key: "invoice",
    columns: [{ name: "supplier", type: "select" }],
  });
  expect(toast).toHaveBeenCalledWith({
    title: "Imported into invoices",
    description:
      "1 row added, 1 row updated, 1 row skipped (line 4: It has no invoice).",
  });
});

test("into an existing collection, its own fields keep their types, a new one takes the type picked, and no key is asked", async () => {
  const sent: { previewFor?: string | null; settings?: unknown } = {};
  serveImport(sent, { held: 1 });
  const queryClient = new QueryClient();
  queryClient.setQueryData(["/api/pages/p1"], {});
  render(<ImportCSV collectionID="invoices" collectionName="Invoices" />, {
    queryClient,
  });

  const dialog = await chooseFile();
  await within(dialog).findByText(/Rows whose invoice matches a row here/);
  expect(sent.previewFor).toBe("invoices");
  expect(
    within(dialog).getByText("New fields: supplier, amount, paid"),
  ).toBeTruthy();
  expect(within(dialog).queryByLabelText("Type of invoice")).toBeNull();
  expect(within(dialog).queryByLabelText("Each row is named by")).toBeNull();
  await userEvent.click(within(dialog).getByLabelText("Type of amount"));
  await userEvent.click(await screen.findByRole("option", { name: "Text" }));
  await userEvent.click(
    within(dialog).getByRole("button", { name: "Import 2 rows" }),
  );

  await waitFor(() =>
    expect(sent.settings).toEqual({
      collection_id: "invoices",
      columns: [{ name: "amount", type: "text" }],
    }),
  );
  await waitFor(() =>
    expect(toast).toHaveBeenCalledWith({
      title: "Imported into Invoices",
      description:
        "1 row added, 1 row updated, 1 imported value waits for your review; your own edit stays until then, 1 row skipped (line 4: It has no invoice).",
    }),
  );
  await waitFor(() =>
    expect(queryClient.getQueryState(["/api/pages/p1"])?.isInvalidated).toBe(
      true,
    ),
  );
  expect(push).not.toHaveBeenCalled();
});

test("a column is offered as the key only while its type can be one", async () => {
  serveImport({});
  const preview = previewOf(null);
  server.use(
    http.post(`${BACKEND}/collections/import/preview`, () =>
      HttpResponse.json({
        ...preview,
        columns: [...preview.columns, { name: "due", type: "date" }],
        key_candidates: ["invoice", "due"],
      }),
    ),
  );
  render(<ImportCSV />);
  const dialog = await chooseFile();

  await userEvent.click(
    await within(dialog).findByLabelText("Each row is named by"),
  );
  expect(screen.queryByRole("option", { name: "due" })).toBeNull();
  await userEvent.click(screen.getByRole("option", { name: "invoice" }));
  await userEvent.click(within(dialog).getByLabelText("Type of due"));
  await userEvent.click(await screen.findByRole("option", { name: "Text" }));
  await userEvent.click(within(dialog).getByLabelText("Each row is named by"));

  expect(await screen.findByRole("option", { name: "due" })).toBeTruthy();
});

test("an import that finishes after its file was replaced leaves the new file open", async () => {
  serveImport({});
  let finish: (() => void) | undefined;
  server.use(
    http.post(`${BACKEND}/collections/import`, async () => {
      await new Promise<void>((resolve) => {
        finish = resolve;
      });
      return HttpResponse.json({ collection: CREATED, added: 2 });
    }),
  );
  render(<ImportCSV />);

  const first = await chooseFile();
  await userEvent.click(
    await within(first).findByRole("button", { name: "Import 2 rows" }),
  );
  await waitFor(() => expect(finish).toBeDefined());
  await userEvent.click(within(first).getByRole("button", { name: "Cancel" }));
  await userEvent.upload(
    screen.getByLabelText("Choose a CSV file"),
    new File([FILE], "b.csv", { type: "text/csv" }),
  );
  await screen.findByText("b.csv: 2 rows.");
  finish?.();

  await waitFor(() => expect(toast).toHaveBeenCalled());
  expect(screen.getByText("b.csv: 2 rows.")).toBeTruthy();
  expect(push).not.toHaveBeenCalled();
});

test("a preview that answers after its dialog closed never shows for the next file", async () => {
  serveImport({});
  const answer: Record<string, () => void> = {};
  server.use(
    http.post(`${BACKEND}/collections/import/preview`, async ({ request }) => {
      const file = (await request.formData()).get("file") as File;
      await new Promise<void>((resolve) => {
        answer[file.name] = resolve;
      });
      const total = file.name === "old.csv" ? 99 : 2;
      return HttpResponse.json({ ...previewOf(null), total });
    }),
  );
  render(<ImportCSV />);

  await userEvent.upload(
    screen.getByLabelText("Choose a CSV file"),
    new File(["a,b\n1,2\n"], "old.csv", { type: "text/csv" }),
  );
  await screen.findByRole("dialog");
  await userEvent.keyboard("{Escape}");
  await waitFor(() => expect(answer["old.csv"]).toBeDefined());
  answer["old.csv"]();
  // The picker's button stops loading once the closed file's preview is back.
  await waitFor(() =>
    expect(
      screen.getByRole<HTMLButtonElement>("button", { name: "Import CSV" })
        .disabled,
    ).toBe(false),
  );
  const dialog = await chooseFile();

  expect(within(dialog).queryByText(/99 rows/)).toBeNull();
  expect(
    within(dialog).queryByRole("button", { name: /^Import \d/ }),
  ).toBeNull();
  await waitFor(() => expect(answer["invoices.csv"]).toBeDefined());
  answer["invoices.csv"]();
  expect(await within(dialog).findByText("invoices.csv: 2 rows.")).toBeTruthy();
});

test("a column named like an object's built-in key is no type pick until made", () => {
  const columns = [
    { name: "constructor", type: "text" as const, options: [], field: null },
  ];

  expect(changedTypes(columns, {})).toEqual([]);
  expect(changedTypes(columns, { constructor: FieldType.number })).toEqual([
    { name: "constructor", type: "number" },
  ]);
});

test("a table Otto showed is kept under the name the person gives it", async () => {
  let body: unknown;
  server.use(
    http.post(`${API}/collections/keep`, async ({ request }) => {
      body = await request.json();
      return HttpResponse.json({
        collection: { ...CREATED, name: "Suppliers" },
        added: 2,
      });
    }),
  );
  render(
    <KeepTable
      source={{
        kind: "shown",
        title: "Suppliers",
        columns: ["Supplier", "Spend"],
        rows: [
          ["Oko", "$1,200"],
          ["Lumen", "$340"],
        ],
      }}
    />,
  );

  await userEvent.click(
    screen.getByRole("button", { name: "Keep as a collection" }),
  );
  const dialog = await screen.findByRole("dialog");
  expect(within(dialog).getByLabelText("Collection name")).toHaveProperty(
    "value",
    "Suppliers",
  );
  await userEvent.click(within(dialog).getByRole("button", { name: "Keep" }));

  await waitFor(() =>
    expect(body).toEqual({
      name: "Suppliers",
      columns: ["Supplier", "Spend"],
      rows: [
        ["Oko", "$1,200"],
        ["Lumen", "$340"],
      ],
    }),
  );
  await waitFor(() =>
    expect(toast).toHaveBeenCalledWith({
      title: "Kept as Suppliers",
      description: "2 rows. Find it under Pages, in Collections.",
    }),
  );
});

test("a table kept part way says the rows stopped and why", async () => {
  const stopped =
    "Your collections hold the most rows they take together (200,000); delete some to add more";
  server.use(
    http.post(`${API}/collections/keep`, () =>
      HttpResponse.json({
        collection: { ...CREATED, name: "Suppliers" },
        added: 0,
        stopped,
      }),
    ),
  );
  render(
    <KeepTable
      source={{
        kind: "shown",
        title: "Suppliers",
        columns: ["a"],
        rows: [["1"]],
      }}
    />,
  );

  await userEvent.click(
    screen.getByRole("button", { name: "Keep as a collection" }),
  );
  const dialog = await screen.findByRole("dialog");
  await userEvent.click(within(dialog).getByRole("button", { name: "Keep" }));

  await waitFor(() =>
    expect(toast).toHaveBeenCalledWith({
      title: "Keeping Suppliers stopped part way",
      description: `${stopped}. 0 rows. Find it under Pages, in Collections.`,
      variant: "destructive",
    }),
  );
});

const SECTION = {
  kind: "latest_result" as const,
  index: 2,
  library_agent_id: "lib-1",
  workflow_name: "Month end",
  run_id: "run-1",
  run_status: "COMPLETED" as const,
  blocks: [
    {
      type: "table" as const,
      title: "Invoices · 20 of 25 rows",
      columns: ["Invoice"],
      rows: [["INV-1"]],
    },
  ],
};
const LIVE = { pageKey: "p1", onRunStarted: vi.fn(), onReviewed: vi.fn() };

test.each([
  ["Invoices · 20 of 25 rows", "Invoices"],
  ["20 of 25 rows", "Month end"],
])("a page's result table %j is kept as %j", async (title, name) => {
  let sent: { path?: string; body?: unknown } = {};
  server.use(
    http.post(
      `${API}/pages/:pageID/sections/:index/keep`,
      async ({ request }) => {
        sent = {
          path: new URL(request.url).pathname,
          body: await request.json(),
        };
        return HttpResponse.json({ collection: CREATED, added: 25 });
      },
    ),
  );
  const section = { ...SECTION, blocks: [{ ...SECTION.blocks[0], title }] };
  render(<LatestResultSection section={section} live={LIVE} pageID="p1" />);

  await userEvent.click(
    await screen.findByRole("button", { name: "Keep as a collection" }),
  );
  const dialog = await screen.findByRole("dialog");
  await userEvent.click(within(dialog).getByRole("button", { name: "Keep" }));

  await waitFor(() =>
    expect(sent).toEqual({
      path: "/api/proxy/api/pages/p1/sections/2/keep",
      body: { name, block: 0, run_id: "run-1" },
    }),
  );
});

test("without the collections flag, or in a page preview, nothing offers to keep a table", async () => {
  render(<LatestResultSection section={SECTION} live={LIVE} />);
  await screen.findByText("INV-1");
  expect(
    screen.queryByRole("button", { name: "Keep as a collection" }),
  ).toBeNull();

  flags.collections = false;
  render(
    <KeepTable source={{ kind: "shown", columns: ["a"], rows: [["1"]] }} />,
  );
  expect(
    screen.queryByRole("button", { name: "Keep as a collection" }),
  ).toBeNull();
});
