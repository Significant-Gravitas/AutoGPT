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

vi.mock("@/components/molecules/Toast/use-toast", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("@/components/molecules/Toast/use-toast")
  >()),
  useToast: () => ({ toast: vi.fn(), dismiss: vi.fn() }),
}));

vi.mock("next/navigation", async (importOriginal) => ({
  ...(await importOriginal<typeof import("next/navigation")>()),
  useParams: () => ({ id: "tickets" }),
  usePathname: () => "/collections/tickets",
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

const API = "/api/proxy/api/collections/tickets";

function ticket(n: number) {
  return {
    id: `r${n}`,
    key: `T-${n}`,
    values: { ticket: `T-${n}`, points: n % 7 },
    pending: {},
    manual_fields: [],
    written_by: "workflow:sync",
    revision: 1,
    created_at: "2026-11-20T09:00:00Z",
    updated_at: "2026-11-21T09:00:00Z",
  };
}

function range(from: number, to: number) {
  return Array.from({ length: to - from }, (_, i) => ticket(from + i));
}

/** 7 tickets, 3 a page (the handler picks the size): the cursor names where
 *  the next page starts. */
function serve() {
  const asked: URLSearchParams[] = [];
  server.use(
    http.get(API, () =>
      HttpResponse.json({
        collection: {
          id: "tickets",
          name: "Tickets",
          fields: [
            { name: "ticket", type: "text" },
            { name: "points", type: "number" },
          ],
          key_field: "ticket",
          title_field: null,
          revision: 1,
          row_count: 7,
          updated_at: "2026-11-21T12:00:00Z",
        },
        limits: { collections: 50, rows: 20000, fields: 30, row_bytes: 8192 },
      }),
    ),
    http.get(`${API}/rows`, ({ request }) => {
      const params = new URL(request.url).searchParams;
      asked.push(params);
      if (params.get("sort") === "points") {
        const sorted = range(0, 7).reverse();
        return HttpResponse.json({
          rows: sorted,
          total: 7,
          next_cursor: null,
        });
      }
      const cursor = params.get("cursor");
      const start = cursor ? Number(cursor.replace("after-", "")) : 0;
      const end = Math.min(start + 3, 7);
      return HttpResponse.json({
        rows: range(start, end),
        total: 7,
        next_cursor: end < 7 ? `after-${end}` : null,
      });
    }),
    http.get(`${API}/rules`, () => HttpResponse.json([])),
  );
  return asked;
}

test("Load more follows the cursor until the last page", async () => {
  const asked = serve();
  render(<CollectionViewPage />);

  expect(await screen.findByText("3 of 7 rows")).toBeDefined();
  await userEvent.click(screen.getByRole("button", { name: "Load more" }));
  expect(await screen.findByText("6 of 7 rows")).toBeDefined();
  await userEvent.click(screen.getByRole("button", { name: "Load more" }));

  await waitFor(() =>
    expect(within(screen.getByRole("table")).getAllByRole("row")).toHaveLength(
      8,
    ),
  );
  expect(screen.queryByRole("button", { name: "Load more" })).toBeNull();
  expect(asked.map((p) => p.get("cursor"))).toEqual([
    null,
    "after-3",
    "after-6",
  ]);
});

test("a header sorts the rows by its column, then the other way", async () => {
  const asked = serve();
  render(<CollectionViewPage />);

  const header = await screen.findByRole("button", { name: "Sort by points" });
  await userEvent.click(header);
  await waitFor(() =>
    expect(
      screen
        .getByRole("columnheader", { name: /points/ })
        .getAttribute("aria-sort"),
    ).toBe("ascending"),
  );
  await userEvent.click(screen.getByRole("button", { name: "Sort by points" }));

  await waitFor(() =>
    expect(
      screen
        .getByRole("columnheader", { name: /points/ })
        .getAttribute("aria-sort"),
    ).toBe("descending"),
  );
  const sorted = asked.filter((p) => p.get("sort") === "points");
  expect(sorted.map((p) => p.get("direction"))).toEqual(["asc", "desc"]);
  expect(sorted.every((p) => p.get("cursor") === null)).toBe(true);
});
