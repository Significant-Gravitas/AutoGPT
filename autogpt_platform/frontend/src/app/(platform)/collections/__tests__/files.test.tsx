import { TEST_BACKEND_BASE_URL } from "@/app/(platform)/copilot/__tests__/sse-helpers";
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
import { runInputs } from "../components/RowButtons/helpers";

vi.mock("@/components/molecules/Toast/use-toast", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("@/components/molecules/Toast/use-toast")
  >()),
  useToast: () => ({ toast: vi.fn(), dismiss: vi.fn() }),
}));

vi.mock("next/navigation", async (importOriginal) => ({
  ...(await importOriginal<typeof import("next/navigation")>()),
  useParams: () => ({ id: "expenses" }),
  usePathname: () => "/collections/expenses",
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

const API = "/api/proxy/api/collections/expenses";
const LUNCH = {
  file_id: "f-lunch",
  name: "lunch.png",
  mime: "image/png",
  size: 2400,
  removed: false,
};
const OLD = {
  file_id: "f-old",
  name: "old.pdf",
  mime: "application/pdf",
  size: 1200,
  removed: true,
};
const ROW = {
  id: "r1",
  key: "Lunch",
  values: { item: "Lunch", receipt: [LUNCH, OLD] },
  pending: {},
  manual_fields: [],
  written_by: "otto",
  revision: 2,
  created_at: "2026-11-20T09:00:00Z",
  updated_at: "2026-11-21T09:00:00Z",
};

function serve(row: object = ROW) {
  const saved: unknown[] = [];
  const uploads: string[] = [];
  server.use(
    http.get(API, () =>
      HttpResponse.json({
        collection: {
          id: "expenses",
          name: "Expenses",
          fields: [
            { name: "item", type: "text" },
            { name: "receipt", type: "file" },
          ],
          key_field: "item",
          title_field: null,
          revision: 4,
          row_count: 1,
          updated_at: "2026-11-21T12:00:00Z",
        },
        limits: { collections: 50, rows: 5000, fields: 30, row_bytes: 8192 },
      }),
    ),
    http.get(`${API}/rows`, () => HttpResponse.json({ rows: [row], total: 1 })),
    http.get(`${API}/rules`, () => HttpResponse.json([])),
    http.patch(`${API}/rows/:rowID`, async ({ request }) => {
      const body = (await request.json()) as { values: unknown };
      saved.push(body.values);
      return HttpResponse.json(ROW);
    }),
    http.post(
      `${TEST_BACKEND_BASE_URL}/api/collections/expenses/files`,
      async ({ request }) => {
        const file = (await request.formData()).get("file") as File;
        uploads.push(file.name);
        return HttpResponse.json({
          file_id: "f-taxi",
          name: file.name,
          mime: "application/pdf",
          size: 900,
          removed: false,
        });
      },
    ),
  );
  return { saved, uploads };
}

test("a file cell shows each file from the owner's files, and one since deleted", async () => {
  serve();
  render(<CollectionViewPage />);

  const table = within(await screen.findByRole("table"));
  const picture = await table.findByRole("img", { name: "lunch.png" });
  expect(picture.getAttribute("src")).toBe(
    "/api/proxy/api/workspace/files/f-lunch/preview?w=64",
  );
  expect(
    table.getByRole("link", { name: /lunch\.png/ }).getAttribute("href"),
  ).toBe("/api/proxy/api/workspace/files/f-lunch/download");
  expect(table.getByText("old.pdf · file removed")).toBeDefined();
  expect(table.queryByRole("link", { name: /old\.pdf/ })).toBeNull();
});

test("adding a file uploads it for the collection, and removing one keeps the rest", async () => {
  const { saved, uploads } = serve();
  render(<CollectionViewPage />);

  const table = within(await screen.findByRole("table"));
  await userEvent.upload(
    await table.findByLabelText("Choose a file for receipt of Lunch"),
    new File(["%PDF-1.4"], "taxi.pdf", { type: "application/pdf" }),
  );
  await waitFor(() => expect(saved).toHaveLength(1));
  await userEvent.click(
    table.getByRole("button", {
      name: "Remove lunch.png from receipt of Lunch",
    }),
  );

  await waitFor(() => expect(saved).toHaveLength(2));
  expect(uploads).toEqual(["taxi.pdf"]);
  expect(saved).toEqual([
    {
      receipt: [
        { file_id: "f-lunch" },
        { file_id: "f-old" },
        { file_id: "f-taxi" },
      ],
    },
    { receipt: [{ file_id: "f-old" }] },
  ]);
});

test("a row button passes a file field as its first file's reference", () => {
  const button = {
    label: "File it",
    library_agent_id: "lib-1",
    graph_id: "graph-1",
    graph_version: 1,
    inputs: { document: "receipt", what: "item" },
  };

  expect(runInputs(button, ROW as never)).toEqual({
    document: "workspace://f-lunch",
    what: "Lunch",
  });
});

test("a newer file Otto attached over mine reads as attached", async () => {
  const taxi = { ...LUNCH, file_id: "f-taxi", name: "taxi.pdf" };
  serve({
    ...ROW,
    pending: { receipt: [taxi] },
    pending_from: {
      receipt: {
        writer: "otto",
        writer_name: "Otto",
        at: "2026-11-21T10:00:00Z",
      },
    },
    manual_fields: ["receipt"],
    written_by: "user",
  });
  render(<CollectionViewPage />);

  await userEvent.click(
    await screen.findByRole("button", {
      name: "Otto wrote a newer receipt of Lunch",
    }),
  );
  const popover = await screen.findByRole("dialog");
  expect(popover.textContent).toContain(
    "Otto attached taxi.pdf after you attached lunch.png, old.pdf.",
  );
  expect(
    within(popover).getByRole("button", { name: "Use taxi.pdf" }),
  ).toBeDefined();
});
