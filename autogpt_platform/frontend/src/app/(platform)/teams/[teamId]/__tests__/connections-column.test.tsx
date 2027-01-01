import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { server } from "@/mocks/mock-server";
import { screen, waitFor, within } from "@/tests/integrations/test-utils";
import { expectTypingKept } from "@/tests/integrations/typing";

import { DESIGN, GENERAL } from "../../__tests__/fixtures";
import {
  GOOGLE,
  MARIA,
  QUINN,
  READS,
  SLACK,
  STRIPE,
  connection,
  renderExpertsTab,
  servePlanStopped,
  serveTeamExperts,
  teamExpert,
} from "./experts";
import { GRACE, NADIA, NICHOLAS, serveTeam, signInAs, signOut } from "./place";

vi.mock("next/navigation", async (importOriginal) => ({
  ...(await importOriginal<typeof import("next/navigation")>()),
  useParams: () => ({ teamId: "team-design" }),
  useRouter: () => ({ push: vi.fn(), replace: vi.fn(), prefetch: vi.fn() }),
  usePathname: () => "/teams/team-design",
  useSearchParams: () => new URLSearchParams(),
}));

const RUN_BY_ME: TeamResponse = { ...DESIGN, is_team_admin: true };

function openTab(
  served: Parameters<typeof serveTeamExperts>[0],
  team = RUN_BY_ME,
) {
  serveTeam({ team });
  serveTeamExperts(served);
  renderExpertsTab();
}

async function list(name: string) {
  await screen.findByRole("region", { name });
  await waitFor(() =>
    expect(
      screen.queryByRole("status", { name: "Loading connections" }),
    ).toBeNull(),
  );
  return within(screen.getByRole("region", { name }));
}

type List = Awaited<ReturnType<typeof list>>;

const rows = (section: List) =>
  section.getAllByRole("listitem").map((row) => row.textContent);

describe("What a team has connected", () => {
  beforeEach(() => signInAs(NADIA));
  afterEach(signOut);

  it("says which account each is, and which experts use it", async () => {
    openTab({
      connections: [
        STRIPE,
        SLACK,
        GOOGLE,
        connection("smtp-1", "smtp", {
          type: "user_password",
          title: "Newsletter",
        }),
        connection("notion-1", "notion", { is_managed: true }),
      ],
      uses: {
        [MARIA.id]: [GOOGLE.id, STRIPE.id],
        [QUINN.id]: [STRIPE.id],
      },
    });
    const design = await list("Design's connections");
    await design.findByText("Signs in as design@acme.test · Maria uses it");
    expect(rows(design)).toEqual([
      "GoogleSigns in as design@acme.test · Maria uses it",
      "NotionLooked after by AutoGPT · no expert uses it",
      "SmtpNewsletter · a username and password · no expert uses it",
      "StripeAcme payments · a key · Maria and Quinn use it",
    ]);
    expect(
      design.getByText("Everyone in Design can use these in their own runs"),
    ).toBeDefined();
    const [acme] = screen.getAllByRole("region", { name: /^From / });
    expect(rows(within(acme))).toEqual([
      "SlackAcme workspace · a key · no expert here uses it",
    ]);
    expect(
      within(acme).getByText(/^Everyone at .+ can use these$/),
    ).toBeDefined();
    expect(screen.queryByText(/connect and remove these/)).toBeNull();
  });

  it("keeps to what it knows when one expert's connections can't be read", async () => {
    openTab({
      connections: [GOOGLE, STRIPE],
      uses: { [QUINN.id]: [GOOGLE.id] },
    });
    server.use(
      http.get(
        `*/api/orgs/:orgId/workspaces/:teamId/experts/${MARIA.id}/connections`,
        () => HttpResponse.json({ detail: "Down" }, { status: 400 }),
      ),
    );
    const design = await list("Design's connections");
    await design.findByText("Signs in as design@acme.test · Quinn uses it");
    expect(rows(design)).toEqual([
      "GoogleSigns in as design@acme.test · Quinn uses it",
      "StripeAcme payments · a key",
    ]);

    await userEvent.click(
      design.getByRole("button", { name: "More for Google, design@acme.test" }),
    );
    await userEvent.click(
      await screen.findByRole("menuitem", {
        name: "Remove for everyone in Design…",
      }),
    );
    const dialog = within(
      await screen.findByRole("dialog", { name: "Remove Google from Design?" }),
    );
    expect(dialog.getByText("Quinn stops using it")).toBeDefined();
    expect(
      dialog.getByText("It isn't known whether Maria uses it"),
    ).toBeDefined();
  });

  it("says before removing one that it can't tell who uses it, when the experts didn't load", async () => {
    serveTeam({ team: RUN_BY_ME });
    serveTeamExperts({ connections: [STRIPE] });
    server.use(
      http.get("*/api/orgs/:orgId/workspaces/:teamId/experts", () =>
        HttpResponse.json({ detail: "Down" }, { status: 400 }),
      ),
    );
    renderExpertsTab();
    const design = await list("Design's connections");
    await userEvent.click(
      design.getByRole("button", { name: "More for Stripe, Acme payments" }),
    );
    await userEvent.click(await screen.findByRole("menuitem"));
    const dialog = within(await screen.findByRole("dialog"));
    expect(
      dialog.getByText("It isn't known which experts use it"),
    ).toBeDefined();
  });

  it("counts the experts once there are more than two", async () => {
    const experts = [MARIA, QUINN, teamExpert("Vera")];
    openTab({
      experts,
      connections: [GOOGLE],
      uses: Object.fromEntries(experts.map(({ id }) => [id, [GOOGLE.id]])),
    });
    expect(
      await screen.findByText(
        "Signs in as design@acme.test · 3 experts use it",
      ),
    ).toBeDefined();
  });

  it("tells a member who connects, and that they may use them", async () => {
    signInAs(GRACE);
    openTab({ permissions: READS, connections: [GOOGLE] }, DESIGN);
    const design = await list("Design's connections");
    expect(
      design.getByText("You can use these in your own runs"),
    ).toBeDefined();
    expect(
      screen.getByText(
        "Design's team admins, and Acme's owner and admins in this team, connect and remove these.",
      ),
    ).toBeDefined();
  });

  it.each([
    [
      RUN_BY_ME,
      "A connection made for Design can be used by everyone in it, and by the experts you choose.",
    ],
    [
      DESIGN,
      "Design's team admins, and Acme's owner and admins in this team, can connect one.",
    ],
  ])("says when there is none", async (team, sentence) => {
    openTab({}, team);
    expect(
      await screen.findByRole("heading", {
        name: "Design has nothing connected yet",
      }),
    ).toBeDefined();
    expect(screen.getByText(sentence)).toBeDefined();
  });

  it("holds back all but eight, and finds one among them", async () => {
    openTab({
      connections: Array.from({ length: 20 }, (_, index) =>
        connection(`c-${index}`, `service_${String(index).padStart(2, "0")}`),
      ),
    });
    const design = await list("Design's connections");
    expect(rows(design)).toHaveLength(8);
    await userEvent.click(design.getByRole("button", { name: "Show all 20" }));
    expect(rows(design)).toHaveLength(20);

    const search = design.getByPlaceholderText<HTMLInputElement>(
      "Search 20 connections",
    );
    await expectTypingKept(search, "service 17");
    expect(rows(design)).toHaveLength(1);
    await userEvent.clear(search);
    await userEvent.type(search, "nowhere");
    expect(
      design.getByText("Nothing in Design matches “nowhere”."),
    ).toBeDefined();
  });

  it("keeps the search while something is searched, however few are left", async () => {
    let connections = Array.from({ length: 9 }, (_, index) =>
      connection(`c-${index}`, `service_${index}`),
    );
    openTab({ connections });
    server.use(
      http.get("*/api/integrations/shared-credentials", () =>
        HttpResponse.json(connections),
      ),
      http.delete("*/api/integrations/shared-credentials/:id", ({ params }) => {
        connections = connections.filter(({ id }) => id !== params.id);
        return HttpResponse.json({ deleted: true, revoked: null });
      }),
    );
    const design = await list("Design's connections");
    const search = design.getByRole("searchbox");
    await userEvent.type(search, "service 3");
    await userEvent.click(design.getByRole("button", { name: /^More for / }));
    await userEvent.click(await screen.findByRole("menuitem"));
    await userEvent.click(
      await screen.findByRole("button", {
        name: "Remove for everyone in Design",
      }),
    );
    expect(
      await design.findByText("Nothing in Design matches “service 3”."),
    ).toBeDefined();
    await userEvent.clear(design.getByRole("searchbox"));
    expect(rows(design)).toHaveLength(8);
  });

  it("lets the organization's admins remove what is everyone's in General, whatever else it has", async () => {
    signInAs(NICHOLAS);
    openTab(
      { experts: [], connections: [SLACK, STRIPE] },
      { ...GENERAL, id: DESIGN.id },
    );
    const acme = await list("From Acme");
    expect(
      acme.getByRole("button", { name: "Connect for Acme" }),
    ).toBeDefined();
    await userEvent.click(
      acme.getByRole("button", { name: "More for Slack, Acme workspace" }),
    );
    expect(
      await screen.findByRole("menuitem", {
        name: "Remove for everyone at Acme…",
      }),
    ).toBeDefined();
    expect(
      screen.queryByRole("button", { name: "Connect for General" }),
    ).toBeNull();
  });

  it("lets the organization's admins connect the first one in General, though it has one of its own", async () => {
    signInAs(NICHOLAS);
    openTab(
      { experts: [], connections: [STRIPE] },
      { ...GENERAL, id: DESIGN.id },
    );
    const acme = await list("From Acme");
    expect(acme.getByText("Acme has nothing connected yet")).toBeDefined();
    expect(
      acme.getByRole("button", { name: "Connect for Acme" }),
    ).toBeDefined();
  });

  it("shows General the organization's alone", async () => {
    openTab(
      { experts: [], connections: [SLACK] },
      { ...GENERAL, id: DESIGN.id },
    );
    const acme = within(await screen.findByRole("region", { name: /^From / }));
    expect(rows(acme)).toEqual(["SlackAcme workspace · a key"]);
    expect(
      screen.getByText("Acme's owner and admins connect and remove these."),
    ).toBeDefined();
    expect(
      screen.queryByRole("region", { name: "General's connections" }),
    ).toBeNull();
  });

  it("tells a member in General who can connect the first one", async () => {
    openTab({ experts: [], connections: [] }, { ...GENERAL, id: DESIGN.id });
    const acme = await list("From Acme");
    expect(
      acme.getByText("Acme's owner and admins can connect one."),
    ).toBeDefined();
    expect(acme.queryByRole("button")).toBeNull();
  });

  it("sends a member to nobody for the first one while the plan has stopped", async () => {
    signInAs(GRACE);
    servePlanStopped();
    openTab({ permissions: READS, connections: [] }, DESIGN);
    const design = await list("Design's connections");
    expect(
      await design.findByText(
        "A connection made for Design can be used by everyone in it.",
      ),
    ).toBeDefined();
    expect(screen.queryByText(/can connect one/)).toBeNull();
    expect(design.queryByRole("button")).toBeNull();
  });

  it("sends nobody in General to somebody else, either", async () => {
    servePlanStopped("none");
    openTab({ experts: [], connections: [] }, { ...GENERAL, id: DESIGN.id });
    const acme = await list("From Acme");
    expect(
      await acme.findByText(
        "A connection made for Acme can be used by everyone in it.",
      ),
    ).toBeDefined();
    expect(acme.queryByRole("button")).toBeNull();
  });

  it("can be asked again when they don't load, with the experts in view", async () => {
    let isDown = true;
    serveTeam({ team: RUN_BY_ME });
    serveTeamExperts();
    server.use(
      http.get("*/api/integrations/shared-credentials", () =>
        isDown
          ? HttpResponse.json({ detail: "Down" }, { status: 400 })
          : HttpResponse.json([GOOGLE]),
      ),
    );
    renderExpertsTab();
    const alert = within(await screen.findByRole("alert"));
    expect(
      alert.getByText("Couldn't load Design's connections."),
    ).toBeDefined();
    expect(screen.getByRole("listitem", { name: "Maria" })).toBeDefined();
    isDown = false;
    await userEvent.click(alert.getByRole("button", { name: "Try again" }));
    expect(
      await screen.findByRole("listitem", { name: "Google" }),
    ).toBeDefined();
  });
});
