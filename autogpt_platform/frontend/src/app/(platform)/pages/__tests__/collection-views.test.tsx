import type { ResolvedPage } from "@/app/api/__generated__/models/resolvedPage";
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

const IDEAS = { collection_id: "ideas", collection_name: "Content ideas" };
const IDEA_COLUMNS = [
  { field: "keyword", type: "text" },
  { field: "status", type: "select", options: ["New", "Drafted"] },
  { field: "published", type: "checkbox" },
  { field: "budget", type: "number", unit: "$" },
];
const KEYWORD = { field: "keyword", type: "text" };
const VOLUME = { field: "volume", type: "number" };
const DRAFT = {
  label: "Draft",
  library_agent_id: "lib-draft",
  graph_id: "graph-draft",
  graph_version: 3,
  inputs: { keyword: "keyword", site: "company.domain" },
};

function idea(id: string, keyword: string, volume: number, status: string) {
  return {
    id,
    values: { keyword, volume, status },
    pending: {},
    manual_fields: [],
    written_by: "workflow:keyword-ideas",
    hops: { "company.domain": "tidewell.com" },
    revision: 2,
    created_at: "2026-11-20T09:00:00Z",
    updated_at: "2026-11-21T09:00:00Z",
  };
}

function page(): ResolvedPage {
  return {
    id: "page-1",
    title: "Content desk",
    revision: 1,
    has_previous: false,
    sections: [
      {
        kind: "collection_board",
        index: 0,
        ...IDEAS,
        group_by: "status",
        card_title: KEYWORD,
        card_fields: [VOLUME],
        read_only: false,
        buttons: [DRAFT],
        columns: [
          {
            option: "New",
            total: 1,
            rows: [idea("i1", "cohort retention chart", 1900, "New")],
          },
          { option: "Drafted", total: 0, rows: [] },
          {
            option: "Posted",
            total: 1,
            rows: [idea("i4", "cohort churn formula", 390, "Posted")],
          },
        ],
      },
      {
        kind: "collection_cards",
        index: 1,
        ...IDEAS,
        title: "Biggest ideas",
        card_title: KEYWORD,
        card_fields: [VOLUME],
        rows: [idea("i1", "cohort retention chart", 1900, "New")],
        total: 4,
        buttons: [],
      },
      {
        kind: "collection_chart",
        index: 2,
        ...IDEAS,
        title: "Search volume by status",
        block: null,
      },
    ],
  } as unknown as ResolvedPage;
}

function serve() {
  const edits: { row: string; body: unknown }[] = [];
  server.use(
    http.get("/api/proxy/api/pages/:pageID", () => HttpResponse.json(page())),
    http.patch(
      "/api/proxy/api/collections/ideas/rows/:rowID",
      async ({ request, params }) => {
        edits.push({ row: String(params.rowID), body: await request.json() });
        return HttpResponse.json(idea("i1", "x", 1, "Drafted"));
      },
    ),
  );
  return edits;
}

test("dragging a card to another column sets the field the board groups by", async () => {
  const edits = serve();
  render(<PageViewPage />);

  const newColumn = await screen.findByRole("region", { name: "New" });
  const card = within(newColumn).getByText("cohort retention chart");
  fireEvent.dragStart(card.closest("[draggable]")!);
  const posted = screen.getByRole("region", { name: "Posted" });
  fireEvent.dragOver(posted);
  fireEvent.drop(posted);

  await waitFor(() => expect(edits).toHaveLength(1));
  expect(edits[0]).toEqual({
    row: "i1",
    body: { values: { status: "Posted" }, based_on: 2 },
  });
});

test("dropping a card in its own column writes nothing", async () => {
  const edits = serve();
  render(<PageViewPage />);

  const newColumn = await screen.findByRole("region", { name: "New" });
  fireEvent.dragStart(
    within(newColumn)
      .getByText("cohort retention chart")
      .closest("[draggable]")!,
  );
  fireEvent.dragOver(newColumn);
  fireEvent.drop(newColumn);

  await new Promise((resolve) => setTimeout(resolve, 50));
  expect(edits).toEqual([]);
});

test("a card's button runs the workflow with that row's value and rereads when it ends", async () => {
  serve();
  const started: unknown[] = [];
  let pageReads = 0;
  server.use(
    http.get("/api/proxy/api/pages/:pageID", () => {
      pageReads += 1;
      return HttpResponse.json(page());
    }),
    http.post(
      "/api/proxy/api/graphs/graph-draft/execute/3",
      async ({ request }) => {
        started.push(await request.json());
        return HttpResponse.json({ id: "run-1", graph_id: "graph-draft" });
      },
    ),
    http.get("/api/proxy/api/graphs/graph-draft/executions/run-1", () =>
      HttpResponse.json({ id: "run-1", status: "COMPLETED" }),
    ),
  );
  render(<PageViewPage />);

  await userEvent.click(
    await screen.findByRole("button", {
      name: "Draft: cohort retention chart",
    }),
  );

  await waitFor(() =>
    expect(started).toEqual([
      { inputs: { keyword: "cohort retention chart", site: "tidewell.com" } },
    ]),
  );
  const readsAfterStart = pageReads;
  await waitFor(() => expect(pageReads).toBeGreaterThan(readsAfterStart), {
    timeout: 8_000,
  });
});

test("cards show their fields and a chart with nothing to show says so", async () => {
  serve();
  render(<PageViewPage />);

  const cards = await screen.findByText("Biggest ideas");
  expect(cards).toBeDefined();
  expect(screen.getByText("1 of 4 rows")).toBeDefined();
  expect(screen.getByText("Nothing to chart yet.")).toBeDefined();
});

test("the activity section words a change as the row's history does", async () => {
  serve();
  const activity = {
    kind: "collection_activity",
    index: 0,
    ...IDEAS,
    columns: IDEA_COLUMNS,
    changes: [
      {
        id: "h3",
        at: "2026-11-21T15:00:00Z",
        row_id: "i1",
        row_title: "cohort retention chart",
        writer: "workflow:w1",
        kind: "changed",
        changes: {
          published: { old: null, new: true },
          budget: { old: 1900, new: 2400 },
        },
      },
    ],
  };
  server.use(
    http.get("/api/proxy/api/pages/:pageID", () =>
      HttpResponse.json({ ...page(), sections: [activity] }),
    ),
  );
  render(<PageViewPage />);

  expect(
    await screen.findByText("A workflow changed published from nothing to Yes"),
  ).toBeDefined();
  expect(
    screen.getByText("A workflow changed budget from $1,900 to $2,400"),
  ).toBeDefined();
});

test("the activity section lists who changed what and opens a changed row", async () => {
  serve();
  const activity = {
    kind: "collection_activity",
    index: 0,
    ...IDEAS,
    columns: IDEA_COLUMNS,
    changes: [
      {
        id: "h2",
        at: "2026-11-21T14:02:00Z",
        row_id: "i1",
        row_title: "cohort retention chart",
        writer: "expert:e1",
        kind: "changed",
        changes: { status: { old: "New", new: "Drafted" } },
      },
      {
        id: "h1",
        at: "2026-11-21T13:00:00Z",
        row_id: null,
        row_title: "old keyword",
        writer: "user",
        kind: "deleted",
        changes: {},
      },
    ],
  };
  server.use(
    http.get("/api/proxy/api/pages/:pageID", () =>
      HttpResponse.json({ ...page(), sections: [activity] }),
    ),
    http.get("/api/proxy/api/collections/ideas", () =>
      HttpResponse.json({
        collection: {
          id: "ideas",
          name: "Content ideas",
          fields: [
            { name: "keyword", type: "text" },
            { name: "status", type: "select", options: ["New", "Drafted"] },
          ],
          key_field: "keyword",
          revision: 1,
          updated_at: "2026-11-21T12:00:00Z",
        },
        limits: { collections: 50, rows: 5000, fields: 30, row_bytes: 8192 },
      }),
    ),
    http.get("/api/proxy/api/collections/ideas/rows/i1", () =>
      HttpResponse.json({
        row: idea("i1", "cohort retention chart", 1900, "Drafted"),
        related: [],
        notes: [],
        history: [],
      }),
    ),
  );
  render(<PageViewPage />);

  expect(
    await screen.findByText("Your expert changed status from New to Drafted"),
  ).toBeDefined();
  expect(screen.getByText("You deleted old keyword")).toBeDefined();
  expect(screen.queryByRole("button", { name: "old keyword" })).toBeNull();

  await userEvent.click(
    screen.getByRole("button", { name: "cohort retention chart" }),
  );
  const panel = within(await screen.findByRole("dialog"));
  expect(
    await panel.findByRole("heading", { name: "cohort retention chart" }),
  ).toBeDefined();
});

test("a section whose collection has a paused rule says why and links to switch it on", async () => {
  serve();
  const [board, ...rest] = page().sections;
  server.use(
    http.get("/api/proxy/api/pages/:pageID", () =>
      HttpResponse.json({
        ...page(),
        sections: [
          {
            ...board,
            paused_rules: [
              {
                name: "Draft new ideas",
                reason: "Ran 60 times in an hour, its limit",
              },
            ],
          },
          ...rest,
        ],
      }),
    ),
  );
  render(<PageViewPage />);

  expect(
    await screen.findByText(
      /The rule .Draft new ideas. paused itself: Ran 60 times in an hour, its limit\./,
    ),
  ).toBeDefined();
  expect(
    screen
      .getByRole("link", { name: "Switch it on again" })
      .getAttribute("href"),
  ).toBe("/collections/ideas");
});

test("a section whose collection is recomputing a formula says so", async () => {
  serve();
  const [board, ...rest] = page().sections;
  server.use(
    http.get("/api/proxy/api/pages/:pageID", () =>
      HttpResponse.json({
        ...page(),
        sections: [{ ...board, recomputing: true }, ...rest],
      }),
    ),
  );
  render(<PageViewPage />);

  expect(
    (await screen.findByRole("status")).textContent?.startsWith(
      "A changed formula is being worked out again",
    ),
  ).toBe(true);
});

test("a card's picture is its file field's first image, from the owner's files", async () => {
  serve();
  const [board, cards, chart] = page().sections as unknown as Record<
    string,
    unknown
  >[];
  const covered = idea("i1", "cohort retention chart", 1900, "New");
  server.use(
    http.get("/api/proxy/api/pages/:pageID", () =>
      HttpResponse.json({
        ...page(),
        sections: [
          board,
          {
            ...cards,
            image_field: "cover",
            rows: [
              {
                ...covered,
                values: {
                  ...covered.values,
                  cover: [
                    {
                      file_id: "f-brief",
                      name: "brief.pdf",
                      mime: "application/pdf",
                      size: 1200,
                      removed: false,
                    },
                    {
                      file_id: "f-cover",
                      name: "cover.png",
                      mime: "image/png",
                      size: 2400,
                      removed: false,
                    },
                  ],
                },
              },
            ],
          },
          chart,
        ],
      }),
    ),
  );
  render(<PageViewPage />);

  const picture = await screen.findByRole("img", { name: "cover.png" });
  expect(picture.getAttribute("src")).toBe(
    "/api/proxy/api/workspace/files/f-cover/preview?w=400",
  );
  expect(screen.getAllByRole("img")).toHaveLength(1);
});
