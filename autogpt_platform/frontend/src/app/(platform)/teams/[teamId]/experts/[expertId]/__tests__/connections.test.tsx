import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
  servePlan,
  STOPPED,
} from "@/app/(platform)/components/PlanLine/__tests__/serve-plan";
import type { ExpertWorkflowRef } from "@/app/api/__generated__/models/expertWorkflowRef";
import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import type { SharedCredentialMeta } from "@/app/api/__generated__/models/sharedCredentialMeta";
import type { TeamExpertPermissions } from "@/app/api/__generated__/models/teamExpertPermissions";
import { server } from "@/mocks/mock-server";
import { leaveCompany, openCompany } from "@/tests/integrations/company";
import {
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";

import { GOOGLE, SLACK, STRIPE, connection } from "../../../__tests__/experts";
import TeamExpertPage from "../page";
import {
  EXPERT_URL,
  MANAGER,
  MEMBER,
  serveExpert,
  serveTeam,
} from "./fixtures";

vi.mock("next/navigation", async (importOriginal) => ({
  ...(await importOriginal<typeof import("next/navigation")>()),
  useRouter: () => ({ push: vi.fn(), prefetch: vi.fn(), replace: vi.fn() }),
  usePathname: () => "/teams/design/experts/maria",
  useParams: () => ({ teamId: "design", expertId: "maria" }),
  useSearchParams: () => new URLSearchParams(),
}));
vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({
    user: { id: "user-lee" },
    isLoggedIn: true,
    isUserLoading: false,
  }),
}));

function workflow(name: string, ...providers: string[]): ExpertWorkflowRef {
  return {
    id: `w-${name}`,
    name,
    description: null,
    store_listing_version_id: null,
    library_agent_id: `library-${name}`,
    graph_id: `g-${name}`,
    integration_providers: providers,
  };
}

const ofDesign = (one: SharedCredentialMeta) => ({ ...one, team_id: "design" });

interface Served {
  permissions?: TeamExpertPermissions;
  workflows?: ExpertWorkflowRef[];
  connections?: SharedCredentialMeta[];
  /** The ids of the ones Maria uses. */
  uses?: string[];
  /** What the expert's own answer says it uses, where that is behind. */
  providersSaid?: string[];
  tab?: string;
}

/** Maria's page. Gives back what was switched on. */
function openPage({
  permissions = MANAGER,
  workflows = [],
  connections = [ofDesign(GOOGLE), ofDesign(STRIPE), SLACK],
  uses = [GOOGLE.id],
  providersSaid,
  tab = "",
}: Served = {}) {
  const given: string[] = [];
  const used = new Set(uses);
  const list = () => ({
    permissions,
    connections: connections
      .filter(({ id }) => used.has(id))
      .map((one) => ({ ...one, owner: one.team_id ? "team" : "organization" })),
  });
  serveTeam();
  const providers = () =>
    connections
      .filter(({ id }) => used.has(id))
      .map(({ provider }) => provider);
  serveExpert(permissions, () => ({
    workflows,
    connected_providers: providersSaid ?? providers(),
  }));
  server.use(
    http.get("*/api/integrations/shared-credentials", () =>
      HttpResponse.json(connections),
    ),
    http.get(`${EXPERT_URL}/connections`, () => HttpResponse.json(list())),
    http.post(`${EXPERT_URL}/connections`, async ({ request }) => {
      const { credential_id: id } = (await request.json()) as {
        credential_id: string;
      };
      given.push(id);
      used.add(id);
      return HttpResponse.json(list());
    }),
    http.delete(`${EXPERT_URL}/connections/:id`, ({ params }) => {
      used.delete(String(params.id));
      return new HttpResponse(null, { status: 204 });
    }),
    http.get(`${EXPERT_URL}/routines`, () =>
      HttpResponse.json({ permissions, routines: [] }),
    ),
    http.get(`${EXPERT_URL}/runs`, () =>
      HttpResponse.json({ permissions, runs: [], next_cursor: null }),
    ),
  );
  render(
    <NuqsTestingAdapter searchParams={tab} hasMemory>
      <TeamExpertPage />
    </NuqsTestingAdapter>,
  );
  return given;
}

const region = async (name: string) =>
  within(await screen.findByRole("region", { name }));

async function rows() {
  const card = await region("What Maria works with");
  await waitFor(() =>
    expect(card.getAllByRole("listitem")).not.toHaveLength(1),
  );
  return card.getAllByRole("listitem").map((row) => row.textContent);
}

beforeEach(openCompany);

afterEach(() => {
  vi.useRealTimers();
  leaveCompany();
});

describe("What a team's expert works with, on its Overview", () => {
  it("counts its workflows and names its connections, each with whose it is", async () => {
    openPage({
      workflows: [workflow("Audit"), workflow("Publish", "webflow")],
      uses: [GOOGLE.id, SLACK.id],
    });

    expect(await rows()).toEqual([
      "2 workflows1 needs Webflow",
      "GoogleDesign's",
      "SlackAcme's",
    ]);
  });

  it.each([
    [
      [workflow("A", "webflow", "notion")],
      "1 workflow1 needs Webflow and Notion",
    ],
    [
      [workflow("A", "webflow", "notion", "airtable")],
      "1 workflow1 needs 3 connections",
    ],
    [
      [workflow("A", "webflow"), workflow("B", "notion")],
      "2 workflows2 need a connection",
    ],
    [[], "No workflows yet"],
  ])("says what they wait for (%#)", async (workflows, line) => {
    openPage({ workflows });

    expect((await rows())[0]).toBe(line);
  });

  it("shows four connections, tells two of a kind apart, and counts the rest", async () => {
    const more = ["a", "b", "c", "d", "e"].map((id) =>
      ofDesign(
        connection(id, "google", {
          type: "oauth2",
          username: `${id}@acme.test`,
        }),
      ),
    );
    openPage({ connections: more, uses: more.map(({ id }) => id) });

    expect((await rows()).slice(1)).toEqual([
      "Google (a@acme.test)Design's",
      "Google (b@acme.test)Design's",
      "Google (c@acme.test)Design's",
      "Google (d@acme.test)Design's",
      "and 1 more",
    ]);
  });

  it("opens each on its tab", async () => {
    openPage({ uses: [] });
    await rows();
    await userEvent.click(
      screen.getByRole("button", { name: "No connections yet" }),
    );

    expect(
      await screen.findByRole("tab", { name: "Connections", selected: true }),
    ).toBeDefined();
  });

  it("says when the connections can't be read, and reads them again on request", async () => {
    let isDown = true;
    openPage();
    server.use(
      http.get("*/api/integrations/shared-credentials", () =>
        isDown
          ? HttpResponse.json({ detail: "no" }, { status: 400 })
          : HttpResponse.json([ofDesign(GOOGLE)]),
      ),
    );

    expect(
      await screen.findByText("Couldn't load Maria's connections."),
    ).toBeDefined();

    isDown = false;
    await userEvent.click(screen.getByRole("button", { name: "Try again" }));
    expect(
      await screen.findByRole("button", { name: /^Google\s*Design's$/ }),
    ).toBeDefined();
  });
});

describe("The Workflows tab", () => {
  it("says under a workflow what it waits for", async () => {
    openPage({
      workflows: [workflow("Audit", "google"), workflow("Publish", "webflow")],
      tab: "?tab=workflows",
    });

    const list = await region("Workflows");
    const needs = await list.findByText("Needs Webflow");
    expect(list.queryByText("Needs Google")).toBeNull();
    expect(needs.parentElement?.querySelector("svg")).not.toBeNull();
  });

  it("goes by the connections themselves where the expert's answer is behind", async () => {
    openPage({
      workflows: [workflow("Audit", "google"), workflow("Refunds", "stripe")],
      uses: [STRIPE.id],
      providersSaid: ["google"],
      tab: "?tab=workflows",
    });

    const list = await region("Workflows");
    expect(await list.findByText("Needs Google")).toBeDefined();
    expect(list.queryByText("Needs Stripe")).toBeNull();
  });

  it("says it to a member without the warning sign", async () => {
    openPage({
      permissions: MEMBER,
      workflows: [workflow("Publish", "webflow")],
      tab: "?tab=workflows",
    });

    const needs = await (await region("Workflows")).findByText("Needs Webflow");
    expect(needs.parentElement?.querySelector("svg")).toBeNull();
  });
});

describe("The Connections tab", () => {
  it("switches one on and off for the expert at once", async () => {
    const given = openPage({ tab: "?tab=connections" });
    const tab = await region("What Maria can use");
    const stripe = await tab.findByRole("switch", {
      name: /^Maria can use Stripe, /,
    });
    expect(stripe.getAttribute("aria-checked")).toBe("false");

    await userEvent.click(stripe);
    await waitFor(() => expect(given).toEqual([STRIPE.id]));
    await waitFor(() =>
      expect(stripe.getAttribute("aria-checked")).toBe("true"),
    );
    expect(tab.queryByRole("button", { name: "Done" })).toBeNull();
  });

  it("tells the rest of the page what was switched on", async () => {
    openPage({
      workflows: [workflow("Invoices", "stripe")],
      tab: "?tab=workflows",
    });
    const list = await region("Workflows");
    expect(await list.findByText("Needs Stripe")).toBeDefined();

    await userEvent.click(screen.getByRole("tab", { name: "Connections" }));
    await userEvent.click(
      await screen.findByRole("switch", { name: /^Maria can use Stripe, / }),
    );
    await userEvent.click(screen.getByRole("tab", { name: "Workflows" }));
    await waitFor(() => expect(screen.queryByText("Needs Stripe")).toBeNull());
  });

  it("offers what its workflows need and the team has none of", async () => {
    openPage({
      workflows: [workflow("Publish", "webflow")],
      tab: "?tab=connections",
    });

    const gap = await region("Webflow");
    expect(await gap.findByText("Maria needs it")).toBeDefined();
  });

  it("lets a member read it, with nothing to press", async () => {
    openPage({ permissions: MEMBER, tab: "?tab=connections" });
    const tab = await region("What Maria can use");

    expect(
      await tab.findByRole("img", { name: "Maria uses it" }),
    ).toBeDefined();
    expect(tab.getAllByText("Not used")).toHaveLength(2);
    expect(tab.queryByRole("switch")).toBeNull();
  });

  it("tells a member what waits while the plan has stopped", async () => {
    servePlan("ended");
    openPage({
      permissions: MEMBER,
      workflows: [workflow("Publish", "webflow")],
      tab: "?tab=connections",
    });

    const gap = await region("Webflow");
    expect(
      await gap.findByText("Design has none. Publish waits for it."),
    ).toBeDefined();
    expect(gap.queryByRole("button")).toBeNull();
  });

  it("sends a member to nobody for the first one while the plan has stopped", async () => {
    servePlan("ended");
    openPage({
      permissions: MEMBER,
      connections: [],
      tab: "?tab=connections",
    });

    const tab = await region("What Maria can use");
    expect(
      await tab.findByText(
        "A connection made for Design can be used by everyone in it.",
      ),
    ).toBeDefined();
    expect(tab.queryByText(/can connect one/)).toBeNull();
  });

  it("shows eight of many, and all on request; a used or needed one is always there", async () => {
    const many = Array.from({ length: 12 }, (_, index) =>
      ofDesign(
        connection(`c-${index}`, "google", {
          type: "oauth2",
          username: `p${String(index).padStart(2, "0")}@acme.test`,
        }),
      ),
    );
    openPage({
      connections: [...many, ofDesign(STRIPE)],
      workflows: [workflow("Refunds", "stripe")],
      uses: ["c-11"],
      tab: "?tab=connections",
    });
    const list = await region("Design's");
    expect(await list.findByText("Maria needs it")).toBeDefined();
    expect(list.getAllByRole("listitem")).toHaveLength(10);

    const used = list.getByRole("switch", {
      name: /^Maria can use Google, Signs in as p11@acme\.test/,
    });
    await userEvent.click(used);
    await waitFor(() =>
      expect(used.getAttribute("aria-checked")).toBe("false"),
    );
    expect(list.getAllByRole("listitem")).toHaveLength(10);

    await userEvent.click(list.getByRole("button", { name: "Show all 13" }));
    expect(list.getAllByRole("listitem")).toHaveLength(13);
  });

  it.each<[OrgPlanResponse["state"], string, string]>([
    [...STOPPED[0], "until the plan is renewed."],
    [...STOPPED[1], "until Acme has a plan."],
    [...STOPPED[2], "until Acme has a plan again."],
  ])(
    "turns nothing on once the plan has stopped (%s), but still off",
    async (state, reason, until) => {
      vi.useFakeTimers({
        now: new Date("2026-12-23T15:00:00Z"),
        toFake: ["Date"],
      });
      servePlan(state);
      openPage({ tab: "?tab=connections" });
      const tab = await region("What Maria can use");
      const stripe = await tab.findByRole<HTMLButtonElement>("switch", {
        name: /^Maria can use Stripe, /,
      });

      await waitFor(() => expect(stripe.disabled).toBe(true));
      expect(
        tab.getByRole<HTMLButtonElement>("switch", {
          name: /^Maria can use Google, /,
        }).disabled,
      ).toBe(false);
      expect(
        tab.getByText(new RegExp(`It can't be turned back on ${until}$`)),
      ).toBeDefined();
      // The line over the tabs has said the rest.
      expect(tab.queryByText(/nothing new can be turned on/)).toBeNull();
      await userEvent.hover(tab.getAllByTestId("read-only-reason")[0]);
      expect((await screen.findAllByText(reason)).length).toBeGreaterThan(0);
    },
  );
});
