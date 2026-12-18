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

const API = "/api/proxy/api/collections";
const DEALS = {
  id: "deals",
  name: "Deals",
  fields: [
    { name: "deal", type: "text" },
    { name: "stage", type: "select", options: ["Lead", "Closed won"] },
  ],
  key_field: "deal",
  title_field: null,
  revision: 2,
  row_count: 0,
  updated_at: "2026-11-21T12:00:00Z",
};
const RULE = {
  collection_id: "deals",
  library_agent_id: "lib-welcome",
  workflow_name: "Send welcome pack",
  inputs: { deal: "deal" },
  hourly_cap: 60,
  daily_cap: 500,
  updated_at: "2026-11-21T12:00:00Z",
};
const WON = {
  ...RULE,
  id: "rule-won",
  name: "Welcome new customers",
  event: "field_set_to",
  field: "stage",
  value: "Closed won",
  enabled: true,
  paused_reason: null,
  runs_last_hour: 3,
};
const ADDED = {
  ...RULE,
  id: "rule-added",
  name: "Score new deals",
  event: "row_added",
  field: null,
  value: null,
  enabled: true,
  paused_reason: "Ran 60 times in an hour, its limit",
  runs_last_hour: 60,
};

interface Write {
  method: string;
  url: string;
  body: unknown;
}

function serve(
  writes: Write[],
  rules: Array<Record<string, unknown>> = [WON, ADDED],
) {
  // The list answers what the switches and deletes did, as the server's does.
  let listed = rules;
  server.use(
    http.get(`${API}/deals`, () =>
      HttpResponse.json({
        collection: DEALS,
        limits: { collections: 50, rows: 5000, fields: 30, row_bytes: 8192 },
      }),
    ),
    http.get(`${API}/deals/rows`, () =>
      HttpResponse.json({ rows: [], total: 0 }),
    ),
    http.get(`${API}/deals/rules`, () => HttpResponse.json(listed)),
    http.patch(`${API}/deals/rules/:ruleID`, async ({ request, params }) => {
      writes.push({
        method: "PATCH",
        url: request.url,
        body: await request.json(),
      });
      listed = listed.map((rule) =>
        rule.id === params.ruleID ? { ...rule, paused_reason: null } : rule,
      );
      return HttpResponse.json({ ...ADDED, paused_reason: null });
    }),
    http.delete(`${API}/deals/rules/:ruleID`, ({ request, params }) => {
      writes.push({ method: "DELETE", url: request.url, body: null });
      listed = listed.filter((rule) => rule.id !== params.ruleID);
      return new HttpResponse(null, { status: 204 });
    }),
  );
}

test("each rule says what runs it, how often it ran, and why it paused", async () => {
  serve([]);
  render(<CollectionViewPage />);

  const rules = within(await screen.findByRole("region", { name: "Rules" }));
  expect(
    await rules.findByText(
      "When stage changes to Closed won, run Send welcome pack",
    ),
  ).toBeDefined();
  expect(
    rules.getByText(
      "Ran 3 times in the last hour · at most 60 an hour and 500 a day",
    ),
  ).toBeDefined();
  expect(
    rules.getByText("When a row is added, run Send welcome pack"),
  ).toBeDefined();
  expect(
    rules.getByText(/^Paused: Ran 60 times in an hour, its limit\./),
  ).toBeDefined();
  expect(
    rules
      .getByRole("switch", { name: "Rule Welcome new customers" })
      .getAttribute("aria-checked"),
  ).toBe("true");
  expect(
    rules
      .getByRole("switch", { name: "Rule Score new deals" })
      .getAttribute("aria-checked"),
  ).toBe("false");
});

test("each rule says what its runs cost over the last 30 days", async () => {
  serve(
    [],
    [
      { ...WON, runs_last_30_days: 14, cost_last_30_days_cents: 4210 },
      { ...WON, id: "rule-free", name: "Log new deals", runs_last_30_days: 1 },
      // A rule listed before these fields existed.
      ADDED,
    ],
  );
  render(<CollectionViewPage />);

  const region = await screen.findByRole("region", { name: "Rules" });
  const rules = within(region);
  expect(
    await rules.findByText("$42.10 in the last 30 days, over 14 runs"),
  ).toBeDefined();
  expect(
    rules.getByText("$0.00 in the last 30 days, over 1 run"),
  ).toBeDefined();
  expect(rules.getByText("No runs in the last 30 days")).toBeDefined();
  // Home's notice for a paused rule links here.
  expect(region.id).toBe("rules");
});

test("a date rule says how far from the date it runs", async () => {
  const dated = [-3, 0, 1].map((days) => ({
    ...WON,
    id: `rule-${days}`,
    name: `Remind ${days}`,
    event: "date_reached",
    field: "close_date",
    value: null,
    days,
  }));
  serve([], dated);
  render(<CollectionViewPage />);

  const rules = within(await screen.findByRole("region", { name: "Rules" }));
  expect(
    await rules.findByText("3 days before close_date, run Send welcome pack"),
  ).toBeDefined();
  expect(rules.getByText("On close_date, run Send welcome pack")).toBeDefined();
  expect(
    rules.getByText("1 day after close_date, run Send welcome pack"),
  ).toBeDefined();
});

test.each([
  { name: "call", type: "date" },
  // A rename keeps the rule's field as it was, now the field's earlier name.
  { name: "meeting", type: "date", aliases: ["call"] },
])(
  "a rule on a time shows that time in the collection's zone, as the table does ($name)",
  async (call) => {
    serve([]);
    server.use(
      http.get(`${API}/deals`, () =>
        HttpResponse.json({
          collection: { ...DEALS, fields: [...DEALS.fields, call] },
          limits: { collections: 50, rows: 5000, fields: 30, row_bytes: 8192 },
          zone: "America/New_York",
        }),
      ),
      http.get(`${API}/deals/rules`, () =>
        HttpResponse.json([
          { ...WON, field: "call", value: "2026-12-14T08:00:00Z" },
        ]),
      ),
      // The profile's zone is not the one the server reads edits in.
      http.get("/api/proxy/api/auth/user/timezone", () =>
        HttpResponse.json({ timezone: "Asia/Tokyo" }),
      ),
    );
    render(<CollectionViewPage />);

    const rules = within(await screen.findByRole("region", { name: "Rules" }));
    expect(
      await rules.findByText(
        "When call changes to 2026-12-14 03:00 EST, run Send welcome pack",
      ),
    ).toBeDefined();
  },
);

test("rules that fail to load say so rather than that there are none", async () => {
  serve([]);
  server.use(
    http.get(`${API}/deals/rules`, () =>
      HttpResponse.json({ detail: "Rules are unavailable" }, { status: 500 }),
    ),
  );
  render(<CollectionViewPage />);

  const rules = within(await screen.findByRole("region", { name: "Rules" }));
  expect(await rules.findByText("Rules are unavailable")).toBeDefined();
  expect(rules.queryByText("No rules yet.")).toBeNull();
});

test("switching a paused rule on unpauses it, and a rule can be deleted", async () => {
  const writes: Write[] = [];
  serve(writes);
  render(<CollectionViewPage />);

  const rules = within(await screen.findByRole("region", { name: "Rules" }));
  await userEvent.click(
    await rules.findByRole("switch", { name: "Rule Score new deals" }),
  );
  await waitFor(() => expect(writes).toHaveLength(1));
  expect(writes[0].url).toContain("/collections/deals/rules/rule-added");
  expect(writes[0].body).toEqual({ enabled: true });
  await waitFor(() =>
    expect(
      rules
        .getByRole("switch", { name: "Rule Score new deals" })
        .getAttribute("aria-checked"),
    ).toBe("true"),
  );

  await userEvent.click(
    rules.getByRole("button", { name: "Delete rule Welcome new customers" }),
  );
  await waitFor(() => expect(writes).toHaveLength(2));
  expect(writes[1]).toMatchObject({ method: "DELETE" });
  expect(writes[1].url).toContain("/collections/deals/rules/rule-won");
  await waitFor(() =>
    expect(rules.queryByText("Welcome new customers")).toBeNull(),
  );
});

function ruleItem(region: HTMLElement, name: string) {
  const item = within(region)
    .getAllByRole("listitem")
    .find((li) => within(li).queryByText(name));
  if (!item) throw new Error(`No rule ${name}`);
  return within(item);
}

test("a rule's monthly limit can be set in dollars, and only to a sum it takes", async () => {
  const writes: Write[] = [];
  serve(writes);
  render(<CollectionViewPage />);

  const region = await screen.findByRole("region", { name: "Rules" });
  await within(region).findByText("Welcome new customers");
  const won = ruleItem(region, "Welcome new customers");
  expect(won.getByText("No monthly limit")).toBeDefined();
  await userEvent.click(won.getByRole("button", { name: "Set a limit" }));

  const field = won.getByLabelText("Monthly limit for Welcome new customers");
  const save = won.getByRole("button", { name: "Save" });
  await userEvent.type(field, "0");
  expect(save.hasAttribute("disabled")).toBe(true);
  await userEvent.clear(field);
  await userEvent.type(field, "10000.01");
  expect(save.hasAttribute("disabled")).toBe(true);
  await userEvent.clear(field);
  await userEvent.type(field, "12.5");
  await userEvent.click(save);

  await waitFor(() => expect(writes).toHaveLength(1));
  expect(writes[0].url).toContain("/collections/deals/rules/rule-won");
  expect(writes[0].body).toEqual({ monthly_cap_cents: 1250 });
});

test("a rule with a monthly limit says where it pauses, and the limit can be removed", async () => {
  const writes: Write[] = [];
  serve(writes, [{ ...WON, monthly_cap_cents: 500 }, ADDED]);
  render(<CollectionViewPage />);

  const region = await screen.findByRole("region", { name: "Rules" });
  await within(region).findByText("Welcome new customers");
  const won = ruleItem(region, "Welcome new customers");
  expect(
    won.getByText(
      "Pauses at $5.00 over 30 days; runs already going still finish",
    ),
  ).toBeDefined();
  expect(
    ruleItem(region, "Score new deals").getByText("No monthly limit"),
  ).toBeDefined();

  await userEvent.click(won.getByRole("button", { name: "Change" }));
  expect(
    (
      won.getByLabelText(
        "Monthly limit for Welcome new customers",
      ) as HTMLInputElement
    ).value,
  ).toContain("5.00");
  await userEvent.click(won.getByRole("button", { name: "Remove" }));

  await waitFor(() => expect(writes).toHaveLength(1));
  expect(writes[0].body).toEqual({ monthly_cap_cents: null });
});
