import { CollectionSection } from "@/app/(platform)/pages/components/Page/components/CollectionSection";
import type { PageCollectionNumbers } from "@/app/api/__generated__/models/pageCollectionNumbers";
import type { ResolvedPage } from "@/app/api/__generated__/models/resolvedPage";
import { server } from "@/mocks/mock-server";
import { render, screen } from "@/tests/integrations/test-utils";
import { http, HttpResponse } from "msw";
import { expect, test, vi } from "vitest";
import PageViewPage from "../[id]/page";

vi.mock("next/navigation", async (importOriginal) => ({
  ...(await importOriginal<typeof import("next/navigation")>()),
  useParams: () => ({ id: "page-1" }),
  usePathname: () => "/pages/page-1",
  useRouter: () => ({ push: vi.fn(), replace: vi.fn(), refresh: vi.fn() }),
  useSearchParams: () => new URLSearchParams(),
}));

vi.mock("@/services/feature-flags/use-get-flag", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("@/services/feature-flags/use-get-flag")
  >()),
  useGetFlag: (flag: string) => flag === "pages" || flag === "collections",
  useFlagStatus: (flag: string) => ({
    enabled: flag === "pages" || flag === "collections",
    ready: true,
    answered: true,
  }),
}));

const LEDGER = { collection_id: "col-1", collection_name: "Invoices" };
const BOOKED = { field: "status", op: "is", value: "Booked" };
const REVIEW = { field: "status", op: "is", value: "Needs review" };
const INVOICE = { field: "invoice_no", type: "text" };

const NUMBERS = {
  kind: "collection_numbers",
  index: 0,
  ...LEDGER,
  block: {
    type: "stats",
    items: [
      { label: "Booked", value: "$1,820.50" },
      { label: "This week", value: "3" },
    ],
  },
  drills: [[BOOKED], null],
} as unknown as PageCollectionNumbers;

function page(): ResolvedPage {
  return {
    id: "page-1",
    title: "Invoices",
    revision: 1,
    has_previous: false,
    sections: [
      NUMBERS,
      {
        kind: "collection_board",
        index: 1,
        ...LEDGER,
        group_by: "status",
        card_title: INVOICE,
        card_fields: [],
        columns: [
          {
            option: "Booked",
            rows: [card("r1", "INV-1")],
            total: 5,
            drill: [BOOKED],
          },
        ],
        read_only: true,
      },
      {
        kind: "collection_chart",
        index: 2,
        ...LEDGER,
        block: {
          type: "chart",
          kind: "bar",
          x_labels: ["Booked", "Needs review"],
          series: [{ name: "Rows", values: [5, 2] }],
        },
        drills: [[BOOKED], [REVIEW]],
      },
    ],
  } as unknown as ResolvedPage;
}

function card(id: string, invoiceNo: string) {
  return {
    id,
    values: { invoice_no: invoiceNo },
    pending: {},
    manual_fields: [],
    revision: 1,
    created_at: "2026-11-21T09:00:00Z",
    updated_at: "2026-11-21T09:00:00Z",
  };
}

function linkedFilter(name: string) {
  const href = screen.getByRole("link", { name }).getAttribute("href") ?? "";
  const url = new URL(href, "http://localhost");
  expect(url.pathname).toBe("/collections/col-1");
  return JSON.parse(url.searchParams.get("filter") ?? "null");
}

test("a number, a board's count and a bar each open the rows they counted", async () => {
  server.use(
    http.get("/api/proxy/api/pages/:pageID", () => HttpResponse.json(page())),
  );
  render(<PageViewPage />);

  expect(await screen.findByText("$1,820.50")).toBeDefined();
  expect(linkedFilter("See the rows behind Booked")).toEqual([BOOKED]);
  // A number one row query can't list stays plain.
  expect(
    screen.queryByRole("link", { name: "See the rows behind This week" }),
  ).toBeNull();
  expect(linkedFilter("See the 5 rows in Booked")).toEqual([BOOKED]);
  expect(linkedFilter("See all 5")).toEqual([BOOKED]);
  expect(linkedFilter("See the rows behind the Needs review bar")).toEqual([
    REVIEW,
  ]);
});

test("a page shown in a chat links no number to its rows", () => {
  render(<CollectionSection section={NUMBERS} />);

  expect(screen.getByText("$1,820.50")).toBeDefined();
  expect(screen.queryByRole("link")).toBeNull();
});
