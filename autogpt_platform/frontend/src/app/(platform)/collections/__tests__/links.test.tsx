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

const BASE = "/api/proxy/api/collections/deals";
const DEALS = {
  id: "deals",
  name: "Deals",
  fields: [
    { name: "deal", type: "text" },
    { name: "company", type: "link", target: "companies" },
    { name: "partners", type: "link", target: "companies", many: true },
  ],
  key_field: "deal",
  title_field: null,
  revision: 2,
  row_count: 1,
  updated_at: "2026-11-21T12:00:00Z",
};
const LIMITS = { collections: 50, rows: 5000, fields: 30, row_bytes: 8192 };
const TIDEWELL = { id: "c1", title: "Tidewell" };
const BRIGHTLINE = { id: "c2", title: "Brightline" };
const OKO = { id: "c3", title: "Oko Studio" };
const ANNUAL = {
  id: "r1",
  key: "Annual plan",
  values: { deal: "Annual plan", company: "c1", partners: ["c3"] },
  links: { company: [TIDEWELL], partners: [OKO] },
  pending: {},
  manual_fields: [],
  written_by: "otto",
  revision: 3,
  created_at: "2026-11-21T09:00:00Z",
  updated_at: "2026-11-21T09:00:00Z",
};

interface Write {
  method: string;
  url: string;
  body: unknown;
}

function serve(writes: Write[], deleteAnswers: Response[] = []) {
  server.use(
    http.get(BASE, () =>
      HttpResponse.json({ collection: DEALS, limits: LIMITS }),
    ),
    http.get(`${BASE}/rows`, () =>
      HttpResponse.json({ rows: [ANNUAL], total: 1 }),
    ),
    http.get("/api/proxy/api/collections/companies/titles", ({ request }) => {
      const search = new URL(request.url).searchParams.get("search") ?? "";
      return HttpResponse.json(
        [TIDEWELL, BRIGHTLINE, OKO].filter((ref) =>
          ref.title.toLowerCase().includes(search.toLowerCase()),
        ),
      );
    }),
    http.patch(`${BASE}/rows/:rowID`, async ({ request }) => {
      writes.push({
        method: "PATCH",
        url: request.url,
        body: await request.json(),
      });
      return HttpResponse.json(ANNUAL);
    }),
    http.delete(`${BASE}/rows/:rowID`, ({ request }) => {
      writes.push({ method: "DELETE", url: request.url, body: null });
      return deleteAnswers.shift() ?? new HttpResponse(null, { status: 204 });
    }),
  );
}

test("a link cell shows the rows it names and writes the one picked by title", async () => {
  const writes: Write[] = [];
  serve(writes);
  render(<CollectionViewPage />);

  const tidewell = await screen.findByRole("link", { name: "Tidewell" });
  expect(tidewell.getAttribute("href")).toBe("/collections/companies");
  expect(screen.getByRole("link", { name: "Oko Studio" })).toBeDefined();

  await userEvent.click(
    screen.getByRole("button", { name: "Choose company of Annual plan" }),
  );
  const company = await screen.findByRole("dialog");
  expect(
    await within(company).findByRole("button", { name: "Oko Studio" }),
  ).toBeDefined();
  await userEvent.type(
    within(company).getByPlaceholderText("Search"),
    "bright",
  );
  await waitFor(() =>
    expect(
      within(company).queryByRole("button", { name: "Oko Studio" }),
    ).toBeNull(),
  );
  await userEvent.click(
    await within(company).findByRole("button", { name: "Brightline" }),
  );
  await userEvent.click(
    screen.getByRole("button", { name: "Choose partners of Annual plan" }),
  );
  const partners = await screen.findByRole("dialog");
  expect(
    within(partners).queryByRole("button", { name: "Oko Studio" }),
  ).toBeNull();
  await userEvent.click(
    await within(partners).findByRole("button", { name: "Tidewell" }),
  );
  await userEvent.click(
    screen.getByRole("button", { name: "Remove Tidewell" }),
  );

  await waitFor(() =>
    expect(writes.map((w) => w.body)).toEqual([
      { values: { company: "c2" }, based_on: 3 },
      { values: { partners: ["c3", "c1"] }, based_on: 3 },
      { values: { company: null }, based_on: 3 },
    ]),
  );
});

test("a link cell's next write waits until the last one has saved", async () => {
  const writes: Write[] = [];
  serve(writes);
  const twoPartners = {
    ...ANNUAL,
    values: { ...ANNUAL.values, partners: ["c3", "c2"] },
    links: { ...ANNUAL.links, partners: [OKO, BRIGHTLINE] },
  };
  let release: () => void = () => {};
  const held = new Promise<void>((resolve) => {
    release = resolve;
  });
  server.use(
    http.get(`${BASE}/rows`, () =>
      HttpResponse.json({ rows: [twoPartners], total: 1 }),
    ),
    http.patch(`${BASE}/rows/:rowID`, async ({ request }) => {
      writes.push({ method: "PATCH", url: request.url, body: null });
      await held;
      return HttpResponse.json({ ...twoPartners, revision: 4 });
    }),
  );
  render(<CollectionViewPage />);
  const removeBrightline = () =>
    screen.getByRole<HTMLButtonElement>("button", {
      name: "Remove Brightline",
    });

  try {
    await userEvent.click(
      await screen.findByRole("button", { name: "Remove Oko Studio" }),
    );
    await waitFor(() => expect(writes).toHaveLength(1));
    // Built from the links still shown, a second removal would put Oko Studio back.
    expect(removeBrightline().disabled).toBe(true);
  } finally {
    release();
  }
  await waitFor(() => expect(removeBrightline().disabled).toBe(false));
});

test("a failed title search says so and can be tried again", async () => {
  serve([]);
  let failing = true;
  server.use(
    http.get("/api/proxy/api/collections/companies/titles", () =>
      failing
        ? HttpResponse.json({ detail: "Search is down" }, { status: 500 })
        : HttpResponse.json([BRIGHTLINE]),
    ),
  );
  render(<CollectionViewPage />);

  await userEvent.click(
    await screen.findByRole("button", {
      name: "Choose company of Annual plan",
    }),
  );
  const picker = await screen.findByRole("dialog");
  const retry = await within(picker).findByRole("button", {
    name: /try again/i,
  });
  expect(within(picker).queryByText("No rows match")).toBeNull();
  failing = false;
  await userEvent.click(retry);

  expect(
    await within(picker).findByRole("button", { name: "Brightline" }),
  ).toBeDefined();
});

test("a held link value names the rows it would link by title", async () => {
  serve([]);
  server.use(
    http.get(`${BASE}/rows`, () =>
      HttpResponse.json({
        rows: [
          {
            ...ANNUAL,
            pending: { company: "c2" },
            pending_from: {
              company: {
                writer: "workflow:g1",
                writer_name: "CRM sync",
                at: "2026-11-21T10:00:00Z",
                titles: ["Brightline"],
              },
            },
          },
        ],
        total: 1,
        waiting: 1,
      }),
    ),
  );
  render(<CollectionViewPage />);

  await userEvent.click(
    await screen.findByRole("button", {
      name: "CRM sync wrote a newer company of Annual plan",
    }),
  );

  expect((await screen.findByRole("dialog")).textContent).toContain(
    "CRM sync linked this to Brightline after you chose Tidewell.",
  );
  expect(screen.getByRole("button", { name: "Use Brightline" })).toBeDefined();
});

test("deleting a row others belong to asks first, then takes them with it", async () => {
  const writes: Write[] = [];
  serve(writes, [
    HttpResponse.json(
      { detail: "Deleting the row would also delete 2 rows", children: 2 },
      { status: 409 },
    ),
  ]);
  render(<CollectionViewPage />);

  await userEvent.click(
    await screen.findByRole("button", { name: "Delete Annual plan" }),
  );
  const ask = await screen.findByRole("dialog", {
    name: "Delete Annual plan?",
  });
  expect(
    within(ask).getByText("2 rows belong to it, and go with it."),
  ).toBeDefined();
  await userEvent.click(
    within(ask).getByRole("button", { name: "Delete all" }),
  );

  await waitFor(() =>
    expect(writes.map((w) => new URL(w.url).search)).toEqual([
      "",
      "?with_children=true",
    ]),
  );
  await waitFor(() =>
    expect(
      screen.queryByRole("dialog", { name: "Delete Annual plan?" }),
    ).toBeNull(),
  );
});

test("a row that one other row belongs to says so in the singular", async () => {
  serve(
    [],
    [
      HttpResponse.json(
        { detail: "Deleting the row would also delete 1 row", children: 1 },
        { status: 409 },
      ),
    ],
  );
  render(<CollectionViewPage />);

  await userEvent.click(
    await screen.findByRole("button", { name: "Delete Annual plan" }),
  );
  const ask = await screen.findByRole("dialog", {
    name: "Delete Annual plan?",
  });

  expect(
    within(ask).getByText("1 row belongs to it, and goes with it."),
  ).toBeDefined();
});

test("a delete that finishes keeps another row's open confirmation", async () => {
  const pilot = {
    ...ANNUAL,
    id: "r2",
    key: "Pilot",
    values: { deal: "Pilot" },
  };
  let finishAnnual: () => void = () => {};
  const annualDeleted = new Promise<void>((resolve) => {
    finishAnnual = resolve;
  });
  let annualGone = false;
  serve([]);
  server.use(
    http.get(`${BASE}/rows`, () =>
      HttpResponse.json({
        rows: annualGone ? [pilot] : [ANNUAL, pilot],
        total: annualGone ? 1 : 2,
      }),
    ),
    http.delete(`${BASE}/rows/:rowID`, async ({ params, request }) => {
      const children = params.rowID === "r1" ? 2 : 1;
      if (new URL(request.url).searchParams.get("with_children") !== "true") {
        return HttpResponse.json(
          { detail: "Deleting the row would also delete rows", children },
          { status: 409 },
        );
      }
      await annualDeleted;
      annualGone = true;
      return new HttpResponse(null, { status: 204 });
    }),
  );
  render(<CollectionViewPage />);

  try {
    await userEvent.click(
      await screen.findByRole("button", { name: "Delete Annual plan" }),
    );
    const annual = await screen.findByRole("dialog", {
      name: "Delete Annual plan?",
    });
    await userEvent.click(
      within(annual).getByRole("button", { name: "Delete all" }),
    );
    await userEvent.click(
      within(annual).getByRole("button", { name: "Cancel" }),
    );
    await waitFor(() =>
      expect(
        screen.queryByRole("dialog", { name: "Delete Annual plan?" }),
      ).toBeNull(),
    );
    await userEvent.click(screen.getByRole("button", { name: "Delete Pilot" }));
    await screen.findByRole("dialog", { name: "Delete Pilot?" });
  } finally {
    finishAnnual();
  }

  // Annual plan's delete lands after Pilot's question opened; the question stays.
  await waitFor(() =>
    expect(
      screen.queryByRole("button", { name: "Delete Annual plan" }),
    ).toBeNull(),
  );
  expect(screen.getByRole("dialog", { name: "Delete Pilot?" })).toBeDefined();
});

test("using a held link value leaves focus on the picker, not a Remove button", async () => {
  const held = {
    ...ANNUAL,
    pending: { company: "c2" },
    pending_from: {
      company: {
        writer: "workflow:g1",
        writer_name: "CRM sync",
        at: "2026-11-21T10:00:00Z",
        titles: ["Brightline"],
      },
    },
  };
  serve([]);
  server.use(
    http.get(`${BASE}/rows`, () =>
      HttpResponse.json({ rows: [held], total: 1, waiting: 1 }),
    ),
    http.post(`${BASE}/rows/:rowID/accept`, () =>
      HttpResponse.json({ ...ANNUAL, revision: 4 }),
    ),
  );
  render(<CollectionViewPage />);

  await userEvent.click(
    await screen.findByRole("button", {
      name: "CRM sync wrote a newer company of Annual plan",
    }),
  );
  await userEvent.click(
    await screen.findByRole("button", { name: "Use Brightline" }),
  );

  await waitFor(() =>
    expect(document.activeElement?.getAttribute("aria-label")).toBe(
      "Choose company of Annual plan",
    ),
  );
});
