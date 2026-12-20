import { server } from "@/mocks/mock-server";
import { act, render, screen, within } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { expect, test, vi } from "vitest";
import CollectionViewPage from "../[id]/page";
import { RECOMPUTE_POLL_MS } from "../[id]/useCollectionView";

vi.mock("@/components/molecules/Toast/use-toast", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("@/components/molecules/Toast/use-toast")
  >()),
  useToast: () => ({ toast: vi.fn(), dismiss: vi.fn() }),
}));

vi.mock("next/navigation", async (importOriginal) => ({
  ...(await importOriginal<typeof import("next/navigation")>()),
  useParams: () => ({ id: "deals" }),
  usePathname: () => "/collections/deals",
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

const API = "/api/proxy/api/collections/deals";
const WEIGHTED = "amount * probability";

function serve({
  recomputing,
  weighted = 250,
  search,
}: {
  recomputing: boolean;
  weighted?: number;
  search?: string;
}) {
  server.use(
    http.get(API, () =>
      HttpResponse.json({
        collection: {
          id: "deals",
          name: "Deals",
          fields: [
            { name: "deal", type: "text" },
            { name: "amount", type: "number" },
            { name: "probability", type: "number" },
            { name: "weighted", type: "number", formula: WEIGHTED },
          ],
          key_field: "deal",
          title_field: null,
          revision: 4,
          row_count: 1,
          updated_at: "2026-11-21T12:00:00Z",
          recomputing,
        },
        limits: { collections: 50, rows: 5000, fields: 30, row_bytes: 8192 },
      }),
    ),
    http.get(`${API}/rows`, ({ request }) => {
      // With a search, only that search's list; any other falls through.
      if (search && new URL(request.url).searchParams.get("search") !== search)
        return;
      return HttpResponse.json({
        rows: [
          {
            id: "r1",
            key: "Annual",
            values: {
              deal: "Annual",
              amount: 1000,
              probability: 0.25,
              weighted,
            },
            pending: {},
            manual_fields: [],
            written_by: "otto",
            revision: 2,
            created_at: "2026-11-20T09:00:00Z",
            updated_at: "2026-11-21T09:00:00Z",
          },
        ],
        total: 1,
      });
    }),
    http.get(`${API}/rules`, () => HttpResponse.json([])),
  );
}

test("a formula's cell shows its value and expression but doesn't edit", async () => {
  serve({ recomputing: false });
  render(<CollectionViewPage />);

  const table = within(await screen.findByRole("table"));
  expect(await table.findByText("250")).toBeDefined();
  expect(table.getByTitle(`= ${WEIGHTED}`)).toBeDefined();
  expect(
    table.queryByRole("button", { name: "Edit weighted of Annual" }),
  ).toBeNull();
  expect(
    table.getByRole("button", { name: "Edit amount of Annual" }),
  ).toBeDefined();
  expect(screen.getByText(`Number = ${WEIGHTED}`)).toBeDefined();
  expect(screen.queryByRole("status")).toBeNull();

  await userEvent.click(screen.getByRole("button", { name: "Add row" }));
  const form = within(screen.getByRole("form", { name: "New row" }));
  expect(form.getByLabelText("amount")).toBeDefined();
  expect(form.queryByLabelText("weighted")).toBeNull();
});

test("a collection recomputing a changed formula says so until it's done", async () => {
  vi.useFakeTimers({ shouldAdvanceTime: true });
  try {
    serve({ recomputing: true });
    render(<CollectionViewPage />);

    expect(
      (await screen.findByRole("status")).textContent?.startsWith(
        "A changed formula is being worked out again",
      ),
    ).toBe(true);

    serve({ recomputing: true, weighted: 300, search: "Ann" });
    await userEvent.type(screen.getByLabelText("Search rows"), "Ann");
    const table = within(screen.getByRole("table"));
    expect(await table.findByText("300")).toBeDefined();

    serve({ recomputing: false, weighted: 500, search: "Ann" });
    await act(async () => {
      vi.advanceTimersByTime(RECOMPUTE_POLL_MS);
    });
    expect(await table.findByText("500")).toBeDefined();
    expect(
      (screen.getByLabelText("Search rows") as HTMLInputElement).value,
    ).toBe("Ann");
    expect(screen.queryByRole("status")).toBeNull();
  } finally {
    vi.useRealTimers();
  }
});

test("a collection that is gone while it recomputes stops being polled", async () => {
  vi.useFakeTimers({ shouldAdvanceTime: true });
  try {
    serve({ recomputing: true });
    render(<CollectionViewPage />);
    await screen.findByRole("status");

    let calls = 0;
    server.use(
      http.get(API, () => {
        calls += 1;
        return HttpResponse.json({ detail: "Not found" }, { status: 404 });
      }),
    );
    for (let poll = 0; poll < 4; poll++) {
      await act(async () => {
        vi.advanceTimersByTime(RECOMPUTE_POLL_MS);
      });
    }
    expect(
      await screen.findByText("This collection is no longer available"),
    ).toBeDefined();
    expect(calls).toBe(1);
  } finally {
    vi.useRealTimers();
  }
});
