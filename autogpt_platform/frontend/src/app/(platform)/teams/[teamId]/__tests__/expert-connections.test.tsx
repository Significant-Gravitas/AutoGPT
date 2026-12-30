import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { getGetV1ListProvidersMockHandler } from "@/app/api/__generated__/endpoints/integrations/integrations.msw";
import { getGetV2ListWorkspacesMockHandler } from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import type { ExpertWorkflowRef } from "@/app/api/__generated__/models/expertWorkflowRef";
import type { TeamMemberResponse } from "@/app/api/__generated__/models/teamMemberResponse";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { server } from "@/mocks/mock-server";
import { screen, waitFor, within } from "@/tests/integrations/test-utils";

import { DESIGN, GENERAL } from "../../__tests__/fixtures";
import {
  MANAGES,
  READS,
  SLACK,
  STRIPE,
  connection,
  renderExpertsTab,
  serveTeamExperts,
  teamExpert,
} from "./experts";
import {
  GRACE,
  LEE,
  NADIA,
  serveTeam,
  signInAs,
  signOut,
  teamMember,
} from "./place";

const toastSpy = vi.hoisted(() => vi.fn(() => ({ dismiss: vi.fn() })));

vi.mock("@/components/molecules/Toast/use-toast", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("@/components/molecules/Toast/use-toast")
  >()),
  toast: toastSpy,
}));

vi.mock("next/navigation", async (importOriginal) => ({
  ...(await importOriginal<typeof import("next/navigation")>()),
  useParams: () => ({ teamId: "team-design" }),
  useRouter: () => ({ push: vi.fn(), replace: vi.fn(), prefetch: vi.fn() }),
  usePathname: () => "/teams/team-design",
  useSearchParams: () => new URLSearchParams(),
}));

function workflow(name: string, providers: string[]): ExpertWorkflowRef {
  return {
    id: name,
    store_listing_version_id: null,
    library_agent_id: null,
    graph_id: null,
    name,
    description: null,
    integration_providers: providers,
  };
}

const RUN_BY_ME: TeamResponse = { ...DESIGN, is_team_admin: true };
const QUINN = teamExpert("Quinn", {
  job_title: "Bookkeeper",
  workflows: [
    workflow("Invoice chaser", ["google", "stripe"]),
    workflow("Month-end pack", ["google"]),
  ],
});

type Served = Parameters<typeof serveTeamExperts>[0];

function openTab(
  served: Served = {},
  team = RUN_BY_ME,
  members?: TeamMemberResponse[],
) {
  serveTeam({ team, members });
  const switched = serveTeamExperts({
    experts: [QUINN],
    connections: [STRIPE, SLACK],
    uses: { [QUINN.id]: [STRIPE.id] },
    ...served,
  });
  renderExpertsTab();
  return switched;
}

const row = async (name = "Quinn") =>
  within(await screen.findByRole("listitem", { name }));

async function openSheet(line: string | RegExp, title: string) {
  await userEvent.click(
    await (await row()).findByRole("button", { name: line }),
  );
  return within(await screen.findByRole("dialog", { name: title }));
}

describe("What a team's expert can use", () => {
  beforeEach(() => {
    toastSpy.mockClear();
    signInAs(NADIA);
  });
  afterEach(signOut);

  it("shows on the row what the expert works with and what it needs", async () => {
    openTab();
    const quinn = await row();
    expect(await quinn.findByAltText("Stripe")).toBeDefined();
    expect(quinn.getByText("Needs Google")).toBeDefined();
    expect(quinn.queryByText(/can connect it/)).toBeNull();
    expect(
      await screen.findByText(
        "An expert uses only the ones chosen for it. Open an expert to choose.",
      ),
    ).toBeDefined();
  });

  it("counts more than two, and shows five logos at most", async () => {
    const all = ["airtable", "github", "hubspot", "linear", "notion", "slack"];
    openTab({
      experts: [
        teamExpert("Quinn", {
          connected_providers: [...all, "stripe"],
          workflows: [workflow("Long one", ["google", "webflow", "zendesk"])],
        }),
      ],
      uses: {},
    });
    const quinn = await row();
    expect(quinn.getByText("Needs 3 connections")).toBeDefined();
    expect(quinn.getAllByRole("img", { name: /^(?!Quinn)/ })).toHaveLength(5);
    expect(quinn.getByText("+2")).toBeDefined();
  });

  it("tells somebody who can't connect who can", async () => {
    signInAs(GRACE);
    openTab({ permissions: READS }, DESIGN, [
      teamMember(NADIA, { is_admin: true }),
      teamMember(LEE, { is_admin: true }),
      teamMember(GRACE),
    ]);
    expect(
      await (
        await row()
      ).findByText("Needs Google. Nadia or Lee can connect it."),
    ).toBeDefined();
    const sheet = await openSheet(/Needs Google/, "What Quinn can use");
    expect(
      sheet.getByText(
        "Quinn works with Design's and Acme's connections, never with yours.",
      ),
    ).toBeDefined();
    const missing = within(
      await sheet.findByRole("region", { name: "Google" }),
    );
    expect(missing.getByText("Quinn needs it")).toBeDefined();
    expect(
      missing.getByText("Design has none. Nadia or Lee can connect it."),
    ).toBeDefined();
    expect(
      within(sheet.getByRole("listitem", { name: "Stripe" })).getByRole("img", {
        name: "Quinn uses it",
      }),
    ).toBeDefined();
    expect(
      within(sheet.getByRole("listitem", { name: "Slack" })).getByText(
        "Not used",
      ),
    ).toBeDefined();
    expect(sheet.queryByRole("switch")).toBeNull();
    expect(sheet.queryByRole("button", { name: /Connect|Done/ })).toBeNull();
  });

  it("says who waits, and switches one connection at a time", async () => {
    const switched = openTab();
    const sheet = await openSheet(/Needs Google/, "What can Quinn use?");
    expect(
      within(await sheet.findByRole("region", { name: "Google" })).getByText(
        "Design has none. Invoice chaser and Month-end pack wait for it.",
      ),
    ).toBeDefined();
    const slack = sheet.getByRole("switch", { name: /can use Slack/ });
    expect(slack.getAttribute("aria-checked")).toBe("false");
    await userEvent.click(slack);
    await waitFor(() =>
      expect(toastSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          title: "Quinn can use Slack",
          description: "Acme keeps it either way.",
        }),
      ),
    );
    expect(slack.getAttribute("aria-checked")).toBe("true");

    const stripe = sheet.getByRole("switch", { name: /can use Stripe/ });
    await userEvent.click(stripe);
    await waitFor(() =>
      expect(toastSpy).toHaveBeenLastCalledWith(
        expect.objectContaining({
          title: "Quinn no longer uses Stripe",
          description: "Design keeps it.",
        }),
      ),
    );
    expect(switched).toEqual([
      [SLACK.id, "on"],
      [STRIPE.id, "off"],
    ]);
    // Its workflow needs Stripe, which is there to be switched on again.
    expect(
      within(sheet.getByRole("listitem", { name: "Stripe" })).getByText(
        "Quinn needs it",
      ),
    ).toBeDefined();
    await userEvent.click(sheet.getByRole("button", { name: "Done" }));
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
  });

  it("puts the switch back when it couldn't be changed", async () => {
    openTab();
    server.use(
      http.post(
        "*/api/orgs/:orgId/workspaces/:teamId/experts/:expertId/connections",
        () => HttpResponse.json({ detail: "Down" }, { status: 400 }),
      ),
    );
    const sheet = await openSheet(/Needs Google/, "What can Quinn use?");
    const slack = await sheet.findByRole("switch", { name: /can use Slack/ });
    await userEvent.click(slack);
    await waitFor(() =>
      expect(toastSpy).toHaveBeenCalledWith(
        expect.objectContaining({ title: "Couldn't change what Quinn uses" }),
      ),
    );
    expect(slack.getAttribute("aria-checked")).toBe("false");
  });

  it("connects what is missing for the team, and lets the expert use it", async () => {
    const connections = [STRIPE, SLACK];
    const switched = openTab({
      connections,
      experts: [
        { ...QUINN, workflows: [workflow("Deals digest", ["hubspot"])] },
      ],
    });
    const given = connection("mine-1", "hubspot", { title: "Sales pipeline" });
    server.use(
      getGetV1ListProvidersMockHandler([
        {
          name: "hubspot",
          service: "hubspot",
          description: "CRM",
          supported_auth_types: ["api_key"],
        },
      ]),
      getGetV2ListWorkspacesMockHandler([GENERAL, RUN_BY_ME]),
      http.post("*/api/integrations/:provider/credentials", () =>
        HttpResponse.json(
          { ...given, title: "Sales pipeline" },
          { status: 201 },
        ),
      ),
      http.post("*/api/integrations/credentials/:id/give", () => {
        connections.push(given);
        return HttpResponse.json({ given: true, credential: given });
      }),
    );
    const sheet = await openSheet(/Needs Hub/i, "What can Quinn use?");
    const missing = within(await sheet.findByRole("region", { name: /^Hub/i }));
    expect(
      missing.getByText("Design has none. Deals digest waits for it."),
    ).toBeDefined();
    await userEvent.click(
      missing.getByRole("button", { name: "Connect for Design" }),
    );
    const dialog = within(
      await screen.findByRole("dialog", { name: "Connect a service" }),
    );
    await userEvent.type(
      await dialog.findByLabelText("Name"),
      "Sales pipeline",
    );
    await userEvent.type(dialog.getByLabelText("API key"), "a-key-to-test");
    await userEvent.click(
      dialog.getByRole("button", { name: "Connect for Design" }),
    );
    await waitFor(() =>
      expect(toastSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          title: "Design has HubSpot",
          description: "Quinn can use it.",
        }),
      ),
    );
    expect(switched).toEqual([["mine-1", "on"]]);
    const hubspot = await sheet.findByRole("switch", {
      name: /can use HubSpot/,
    });
    await waitFor(() =>
      expect(hubspot.getAttribute("aria-checked")).toBe("true"),
    );
  });

  it("offers a first connection where there is nothing to choose from", async () => {
    openTab({
      experts: [teamExpert("Quinn")],
      connections: [],
      uses: {},
    });
    const sheet = await openSheet("No connections yet", "What can Quinn use?");
    expect(
      await sheet.findByRole("heading", {
        name: "Design has nothing connected yet",
      }),
    ).toBeDefined();
    expect(
      sheet.getByRole("button", { name: "Connect for Design" }),
    ).toBeDefined();
  });

  it("can be asked again when it doesn't load", async () => {
    openTab();
    server.use(
      http.get(
        "*/api/orgs/:orgId/workspaces/:teamId/experts/:expertId/connections",
        () => HttpResponse.json({ detail: "Down" }, { status: 400 }),
      ),
    );
    const sheet = await openSheet(/Needs Google/, "What can Quinn use?");
    expect((await sheet.findByRole("alert")).textContent).toContain(
      "Couldn't load what Quinn can use.",
    );
  });
});

describe("The dots of a team's expert", () => {
  beforeEach(() => signInAs(NADIA));
  afterEach(signOut);

  async function entries() {
    await userEvent.click(
      await (await row()).findByRole("button", { name: "Quinn actions" }),
    );
    return (await screen.findAllByRole("menuitem")).map(
      (entry) => entry.textContent,
    );
  }

  it("opens the connections, pauses and fires", async () => {
    openTab({ permissions: MANAGES });
    expect(await entries()).toEqual([
      "Connections",
      "Pause",
      "Edit budget",
      "Fire Quinn",
    ]);
    await userEvent.click(
      screen.getByRole("menuitem", { name: "Connections" }),
    );
    expect(
      await screen.findByRole("dialog", { name: "What can Quinn use?" }),
    ).toBeDefined();
  });

  it("aren't there for somebody who only reads", async () => {
    signInAs(GRACE);
    openTab({ permissions: READS }, DESIGN);
    const quinn = await row();
    expect(quinn.queryByRole("button", { name: "Quinn actions" })).toBeNull();
  });
});
