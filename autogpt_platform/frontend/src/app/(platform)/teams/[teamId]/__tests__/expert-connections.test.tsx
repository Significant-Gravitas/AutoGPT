import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import {
  afterEach,
  beforeEach,
  describe,
  expect,
  it,
  onTestFinished,
  vi,
} from "vitest";

import {
  getGetV1ListCredentialsMockHandler,
  getGetV1ListProvidersMockHandler,
} from "@/app/api/__generated__/endpoints/integrations/integrations.msw";
import { getGetV2ListWorkspacesMockHandler } from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import type { ExpertWorkflowRef } from "@/app/api/__generated__/models/expertWorkflowRef";
import type { TeamMemberResponse } from "@/app/api/__generated__/models/teamMemberResponse";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { server } from "@/mocks/mock-server";
import { act, screen, waitFor, within } from "@/tests/integrations/test-utils";

import { DESIGN, GENERAL } from "../../__tests__/fixtures";
import { settled } from "../../__tests__/settled";
import {
  MANAGES,
  READS,
  SLACK,
  STRIPE,
  connection,
  renderExpertsTab,
  servePlanStopped,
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
  afterEach(() => {
    vi.useRealTimers();
    signOut();
  });

  it("shows on the row what the expert works with and what it needs", async () => {
    openTab();
    const quinn = await row();
    expect(await quinn.findByAltText("Stripe")).toBeDefined();
    expect(quinn.getByRole("button", { name: /Needs Google$/ })).toBeDefined();
    // It shows once the connections are read, and with them who could help.
    expect(
      await screen.findByText(
        "An expert uses only the ones chosen for it. Open an expert to choose.",
      ),
    ).toBeDefined();
    expect(quinn.queryByText(/can connect it/)).toBeNull();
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
    expect(
      quinn.getByRole("button", { name: /Needs 3 connections$/ }),
    ).toBeDefined();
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
      ).findByRole("button", {
        name: /Needs Google\. Nadia or Lee can connect it\.$/,
      }),
    ).toBeDefined();
    const sheet = await openSheet(/Needs Google\. /, "What Quinn can use");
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
    const sheet = await openSheet(/Needs Google$/, "What can Quinn use?");
    expect(
      within(await sheet.findByRole("region", { name: "Google" })).getByText(
        "Design has none. Invoice chaser and Month-end pack wait for it.",
      ),
    ).toBeDefined();
    const slack = sheet.getByRole("switch", { name: /^Quinn can use Slack, / });
    expect(slack.getAttribute("aria-checked")).toBe("false");
    await userEvent.click(slack);
    expect(slack.getAttribute("aria-checked")).toBe("true");
    await waitFor(() => expect(switched).toHaveLength(1));

    const stripe = sheet.getByRole("switch", {
      name: /^Quinn can use Stripe, /,
    });
    await userEvent.click(stripe);
    await waitFor(() =>
      expect(switched).toEqual([
        [SLACK.id, "on"],
        [STRIPE.id, "off"],
      ]),
    );
    // As the server has it by now, not only as it was pressed.
    await waitFor(() => expect(stripe).toHaveProperty("disabled", false));
    expect(stripe.getAttribute("aria-checked")).toBe("false");
    // The switch says it; no message does.
    expect(toastSpy).not.toHaveBeenCalled();
    // Its workflow needs Stripe, which is there to be switched on again.
    expect(
      await within(sheet.getByRole("listitem", { name: "Stripe" })).findByText(
        "Quinn needs it",
      ),
    ).toBeDefined();
    await userEvent.click(sheet.getByRole("button", { name: "Done" }));
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
  });

  it("says which routine loses a connection with it, and that turning it on again isn't enough", async () => {
    openTab({
      routines: { "Weekly invoices": [STRIPE.id], "Monday notes": [] },
    });
    const sheet = await openSheet(/Needs Google$/, "What can Quinn use?");
    expect(
      await sheet.findByText(
        "Turning one off changes Quinn only, routines included. Design keeps the connection. A routine doesn't get it back when it is turned on again.",
      ),
    ).toBeDefined();
    const row = within(sheet.getByRole("listitem", { name: "Stripe" }));
    expect(row.getByText("“Weekly invoices” uses it")).toBeDefined();
    const stripe = sheet.getByRole("switch", {
      name: /^Quinn can use Stripe, /,
    });
    await userEvent.click(stripe);
    expect(
      await sheet.findByText("“Weekly invoices” can't use Stripe any more."),
    ).toBeDefined();
    await waitFor(() => expect(stripe).toHaveProperty("disabled", false));
    await userEvent.click(stripe);
    expect(
      await sheet.findByText("“Weekly invoices” doesn't have Stripe back."),
    ).toBeDefined();
    expect(sheet.queryByText(/any more/)).toBeNull();
  });

  it("doesn't name routines it couldn't read", async () => {
    openTab();
    server.use(
      http.get(
        "*/api/orgs/:orgId/workspaces/:teamId/experts/:id/routines",
        () => HttpResponse.json({ detail: "Down" }, { status: 400 }),
      ),
    );
    const sheet = await openSheet(/Needs Google$/, "What can Quinn use?");
    const stripe = await sheet.findByRole("switch", {
      name: /^Quinn can use Stripe, /,
    });
    expect(
      sheet.getByText(
        /^Turning one off changes Quinn only, routines included\./,
      ),
    ).toBeDefined();
    await userEvent.click(stripe);
    expect(
      await sheet.findByText(
        "Any of Quinn's routines that used Stripe can't use it any more. We couldn't check which ones.",
      ),
    ).toBeDefined();
  });

  it.each([
    [
      "it was turned off all the same",
      true,
      "“Weekly invoices” can't use Stripe any more.",
      "false",
    ],
    [
      "that can't be read either",
      false,
      "We couldn't check whether the change to Stripe was saved. Load this page again to see.",
      "true",
    ],
  ])(
    "looks again when the answer to turning one off gets lost, and %s",
    async (_, canRead, line, isOn) => {
      openTab({ routines: { "Weekly invoices": [STRIPE.id] } });
      const path =
        "*/api/orgs/:orgId/workspaces/:teamId/experts/:expertId/connections";
      const sheet = await openSheet(/Needs Google$/, "What can Quinn use?");
      const stripe = await sheet.findByRole("switch", {
        name: /^Quinn can use Stripe, /,
      });
      await sheet.findByText("“Weekly invoices” uses it");
      server.use(
        http.delete(`${path}/:id`, () => {
          server.use(
            http.get(path, () =>
              canRead
                ? HttpResponse.json({ permissions: MANAGES, connections: [] })
                : HttpResponse.json({ detail: "Down" }, { status: 400 }),
            ),
          );
          return HttpResponse.json({ detail: "Bad gateway" }, { status: 502 });
        }),
      );
      await userEvent.click(stripe);
      expect(await sheet.findByText(line)).toBeDefined();
      await waitFor(() =>
        expect(stripe.getAttribute("aria-checked")).toBe(isOn),
      );
    },
  );

  it("puts the switch back when it couldn't be changed", async () => {
    openTab();
    server.use(
      http.post(
        "*/api/orgs/:orgId/workspaces/:teamId/experts/:expertId/connections",
        () => HttpResponse.json({ detail: "Down" }, { status: 400 }),
      ),
    );
    const sheet = await openSheet(/Needs Google$/, "What can Quinn use?");
    const slack = await sheet.findByRole("switch", {
      name: /^Quinn can use Slack, /,
    });
    await userEvent.click(slack);
    expect((await sheet.findByRole("alert")).textContent).toBe(
      "Couldn't change what Quinn uses. Please try again.",
    );
    expect(slack.getAttribute("aria-checked")).toBe("false");
    expect(toastSpy).not.toHaveBeenCalled();
  });

  it("gives the focus back to the line it opened from, on a phone too", async () => {
    const width = window.innerWidth;
    onTestFinished(() => {
      window.innerWidth = width;
    });
    window.innerWidth = 390;
    openTab();
    const line = await (
      await row()
    ).findByRole("button", { name: /Needs Google$/ });
    const sheet = await openSheet(/Needs Google$/, "What can Quinn use?");
    const drawer = document.querySelector("[data-vaul-drawer]");
    await userEvent.click(sheet.getByRole("button", { name: "Done" }));
    await waitFor(() =>
      expect(drawer?.getAttribute("data-state")).toBe("closed"),
    );
    // The page behind it is there again once it has slid away, which it
    // never does here.
    act(() => {
      drawer?.dispatchEvent(new AnimationEvent("animationend"));
    });
    await waitFor(() => expect(document.activeElement).toBe(line));
  });

  it("tells a member who can turn on what is there already", async () => {
    signInAs(GRACE);
    openTab(
      {
        permissions: READS,
        experts: [{ ...QUINN, workflows: [workflow("Refunds", ["stripe"])] }],
        uses: { [QUINN.id]: [] },
      },
      DESIGN,
    );
    expect(
      await (
        await row()
      ).findByRole("button", {
        name: "Needs Stripe. Nadia can turn it on.",
      }),
    ).toBeDefined();
  });

  it("sends a member to nobody while the plan has stopped", async () => {
    signInAs(GRACE);
    servePlanStopped();
    openTab({ permissions: READS }, DESIGN);

    const sheet = await openSheet(/Needs Google$/, "What Quinn can use");
    expect(
      await sheet.findByText(
        "Design has none. Invoice chaser and Month-end pack wait for it.",
      ),
    ).toBeDefined();
    expect(screen.queryByText(/can connect it/)).toBeNull();
    expect(sheet.queryByRole("button", { name: /Connect/ })).toBeNull();
  });

  it("names nobody who could turn one on while the plan has stopped", async () => {
    signInAs(GRACE);
    servePlanStopped("none");
    serveTeam({ team: DESIGN });
    serveTeamExperts({
      permissions: READS,
      experts: [{ ...QUINN, workflows: [workflow("Refunds", ["stripe"])] }],
      connections: [STRIPE],
      uses: { [QUINN.id]: [] },
    });
    const queryClient = renderExpertsTab();
    const quinn = await row();
    // Nobody is named before the plan and the members are there, either.
    await settled(queryClient);

    expect(quinn.getByRole("button", { name: "Needs Stripe" })).toBeDefined();
  });

  it("says no more than what is needed when it is several", async () => {
    signInAs(GRACE);
    openTab({ permissions: READS, uses: { [QUINN.id]: [] } }, DESIGN);
    const line = await (
      await row()
    ).findByRole("button", { name: "Needs Google and Stripe" });
    expect(line).toBeDefined();
  });

  it("only turns off once the organization's plan has ended", async () => {
    // The sentence names the year in any other one.
    vi.useFakeTimers({
      toFake: ["Date"],
      now: new Date("2026-12-28T10:00:00Z"),
    });
    servePlanStopped();
    openTab();
    const sheet = await openSheet(/Needs Google$/, "What can Quinn use?");
    const slack = await sheet.findByRole("switch", {
      name: /^Quinn can use Slack, /,
    });
    await waitFor(() => expect(slack).toHaveProperty("disabled", true));
    expect(
      sheet.getByRole("switch", { name: /^Quinn can use Stripe, / }),
    ).toHaveProperty("disabled", false);
    expect(
      sheet.getByText(
        "Acme's plan ended on Dec 20, so nothing new can be turned on until it's renewed. Turning one off still works.",
      ),
    ).toBeDefined();
  });

  it("only turns off without any plan, too", async () => {
    servePlanStopped("none");
    openTab();
    const sheet = await openSheet(/Needs Google$/, "What can Quinn use?");
    const slack = await sheet.findByRole("switch", {
      name: /^Quinn can use Slack, /,
    });
    await waitFor(() => expect(slack).toHaveProperty("disabled", true));
    expect(
      sheet.getByRole("switch", { name: /^Quinn can use Stripe, / }),
    ).toHaveProperty("disabled", false);
    expect(
      sheet.getByText(
        "Acme has no plan yet, so nothing new can be connected until it has one. Removing still works.",
      ),
    ).toBeDefined();
    expect(
      sheet.getByText(
        "Acme has no plan yet, so nothing new can be turned on until it has one. Turning one off still works.",
      ),
    ).toBeDefined();
  });

  async function getFromTheGap() {
    const connections = [STRIPE, SLACK];
    const switched = openTab({ connections });
    const mine = {
      ...connection("mine-1", "google", {
        type: "oauth2",
        username: NADIA.email,
      }),
      is_managed: false,
    };
    const sent: unknown[] = [];
    server.use(
      getGetV1ListCredentialsMockHandler([mine]),
      http.post(
        "*/api/integrations/credentials/:id/give",
        async ({ params, request }) => {
          sent.push([params.id, await request.json()]);
          connections.push(mine);
          return HttpResponse.json({ given: true, credential: mine });
        },
      ),
    );
    const sheet = await openSheet(/Needs Google/, "What can Quinn use?");
    await userEvent.click(
      within(await sheet.findByRole("region", { name: "Google" })).getByRole(
        "button",
        { name: "Connect for Design" },
      ),
    );
    const get = within(
      await screen.findByRole("dialog", { name: "Get Google for Design" }),
    );
    return { get, sent, switched };
  }

  it("offers the person's own first, and gives it to the team for this expert", async () => {
    const { get, sent, switched } = await getFromTheGap();
    expect(get.getByText("Signs in as you")).toBeDefined();
    await userEvent.click(
      get.getByRole("button", { name: `Give ${NADIA.email}` }),
    );
    const give = within(
      await screen.findByRole("dialog", {
        name: `Give ${NADIA.email} to Design?`,
      }),
    );
    expect(
      await give.findByText(
        /and the experts you choose, starting with Quinn\.$/,
      ),
    ).toBeDefined();
    expect(sent).toEqual([]);
    await userEvent.click(
      give.getByRole("button", { name: "Give it to Design" }),
    );
    await waitFor(() =>
      expect(toastSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          title: `Design has Google, signed in as ${NADIA.email}`,
          description: "Quinn can use it.",
        }),
      ),
    );
    expect(sent).toEqual([
      ["mine-1", { team_id: DESIGN.id, confirm_sign_in: true }],
    ]);
    expect(switched).toEqual([["mine-1", "on"]]);
  });

  it("doesn't show an earlier refusal the next time", async () => {
    const { get } = await getFromTheGap();
    server.use(
      http.post("*/api/integrations/credentials/:id/give", () =>
        HttpResponse.json({ detail: "Triggers" }, { status: 409 }),
      ),
    );
    await userEvent.click(
      get.getByRole("button", { name: `Give ${NADIA.email}` }),
    );
    await userEvent.click(
      await screen.findByRole("button", { name: "Give it to Design" }),
    );
    const refused = "A trigger uses it. Remove the trigger first.";
    expect(await screen.findByText(refused)).toBeDefined();
    await userEvent.click(screen.getByRole("button", { name: "Keep it mine" }));
    await userEvent.click(
      await screen.findByRole("button", { name: "Connect for Design" }),
    );
    await userEvent.click(
      await screen.findByRole("button", { name: `Give ${NADIA.email}` }),
    );
    expect(
      await screen.findByRole("button", { name: "Give it to Design" }),
    ).toBeDefined();
    expect(screen.queryByText(refused)).toBeNull();
  });

  it("gives the person's own once the plan has stopped, and signs in to nothing new", async () => {
    servePlanStopped("none");
    const { get, sent, switched } = await getFromTheGap();
    await waitFor(() =>
      expect(
        get.getByRole("button", { name: "Sign in for Design" }),
      ).toHaveProperty("disabled", true),
    );
    expect(
      get.getByText(
        "Acme has no plan yet, so nothing new can be connected until it has one.",
      ),
    ).toBeDefined();
    await userEvent.click(
      get.getByRole("button", { name: `Give ${NADIA.email}` }),
    );
    // It isn't turned on for the expert then, so that isn't promised.
    expect(
      await screen.findByText(/, and the experts you choose\.$/),
    ).toBeDefined();
    await userEvent.click(
      await screen.findByRole("button", { name: "Give it to Design" }),
    );
    await waitFor(() =>
      expect(toastSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          title: `Design has Google, signed in as ${NADIA.email}`,
        }),
      ),
    );
    expect(sent).toHaveLength(1);
    // An expert can't be given anything new then.
    expect(switched).toEqual([]);
  });

  async function connectWhatIsMissing() {
    const connections = [STRIPE, SLACK];
    const switched = openTab({
      connections,
      experts: [
        { ...QUINN, workflows: [workflow("Deals digest", ["hubspot"])] },
      ],
    });
    const given = connection("mine-1", "hubspot", { title: "Sales pipeline" });
    let isMade = false;
    server.use(
      http.get("*/api/integrations/credentials", () =>
        HttpResponse.json(isMade ? [given] : []),
      ),
      getGetV1ListProvidersMockHandler([
        {
          name: "hubspot",
          service: "hubspot",
          description: "CRM",
          supported_auth_types: ["api_key"],
        },
      ]),
      getGetV2ListWorkspacesMockHandler([GENERAL, RUN_BY_ME]),
      http.post("*/api/integrations/:provider/credentials", () => {
        isMade = true;
        return HttpResponse.json({ ...given, made_new: true }, { status: 201 });
      }),
      http.post("*/api/integrations/credentials/:id/give", () => {
        connections.push(given);
        return HttpResponse.json({ given: true, credential: given });
      }),
    );
    const sheet = await openSheet(/Needs HubSpot$/, "What can Quinn use?");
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
    await userEvent.click(
      await dialog.findByRole("button", { name: "Change" }),
    );
    expect(
      within(dialog.getByRole("radiogroup")).queryByText("Just you"),
    ).toBeNull();
    await userEvent.type(
      await dialog.findByLabelText("Name"),
      "Sales pipeline",
    );
    await userEvent.type(dialog.getByLabelText("API key"), "a-key-to-test");
    await userEvent.click(
      dialog.getByRole("button", { name: "Connect for Design" }),
    );
    return { sheet, switched };
  }

  it("connects what is missing for the team, and lets the expert use it", async () => {
    const { sheet, switched } = await connectWhatIsMissing();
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
      name: /^Quinn can use HubSpot, /,
    });
    await waitFor(() =>
      expect(hubspot.getAttribute("aria-checked")).toBe("true"),
    );
  });

  it("says that the expert can use it when only the answer to that got lost", async () => {
    const connecting = connectWhatIsMissing();
    const path =
      "*/api/orgs/:orgId/workspaces/:teamId/experts/:expertId/connections";
    server.use(
      http.post(path, () => {
        server.use(
          http.get(path, () =>
            HttpResponse.json({
              permissions: MANAGES,
              connections: [{ id: "mine-1", provider: "hubspot" }],
            }),
          ),
        );
        return HttpResponse.json({ detail: "Bad gateway" }, { status: 502 });
      }),
    );
    const { sheet } = await connecting;
    await waitFor(() =>
      expect(toastSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          title: "Design has HubSpot",
          description: "Quinn can use it.",
        }),
      ),
    );
    expect(sheet.queryByRole("alert")).toBeNull();
  });

  it("keeps a switch where it was put when the list can't be read again", async () => {
    openTab();
    const sheet = await openSheet(/Needs Google$/, "What can Quinn use?");
    const slack = await sheet.findByRole("switch", {
      name: /^Quinn can use Slack, /,
    });
    const stripe = sheet.getByRole("switch", {
      name: /^Quinn can use Stripe, /,
    });
    server.use(
      http.get(
        "*/api/orgs/:orgId/workspaces/:teamId/experts/:expertId/connections",
        () => HttpResponse.json({ detail: "Down" }, { status: 400 }),
      ),
    );
    await userEvent.click(slack);
    await waitFor(() => expect(slack).toHaveProperty("disabled", false));
    expect(slack.getAttribute("aria-checked")).toBe("true");
    await userEvent.click(stripe);
    await waitFor(() => expect(stripe).toHaveProperty("disabled", false));
    expect(stripe.getAttribute("aria-checked")).toBe("false");
  });

  it("says that the team has it when the expert couldn't be given it", async () => {
    const connecting = connectWhatIsMissing();
    server.use(
      http.post(
        "*/api/orgs/:orgId/workspaces/:teamId/experts/:expertId/connections",
        () => HttpResponse.json({ detail: "No" }, { status: 400 }),
      ),
    );
    const { sheet } = await connecting;
    expect(
      await sheet.findByText(
        "Couldn't change what Quinn uses. Please try again.",
      ),
    ).toBeDefined();
    expect(toastSpy).toHaveBeenCalledWith(
      expect.objectContaining({
        title: "Design has HubSpot",
        description:
          "All 9 members of Design can use it. Choose which experts do.",
      }),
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
    const sheet = await openSheet(/Needs Google$/, "What can Quinn use?");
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
