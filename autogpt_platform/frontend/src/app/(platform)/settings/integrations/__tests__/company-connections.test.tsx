import { QueryClient } from "@tanstack/react-query";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, describe, expect, it, vi } from "vitest";

import { getGetV2ListChatConnectionsMockHandler200 } from "@/app/api/__generated__/endpoints/chat/chat.msw";
import {
  getGetV1ListCredentialsMockHandler,
  getGetV1ListProvidersMockHandler,
} from "@/app/api/__generated__/endpoints/integrations/integrations.msw";
import { getGetV2ListWorkspacesMockHandler } from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import {
  GOOGLE,
  SLACK,
  STRIPE,
  servePlanStopped,
} from "@/app/(platform)/teams/[teamId]/__tests__/experts";
import {
  ELENA,
  GRACE,
  LEE,
  NADIA,
  NICHOLAS,
  orgMember,
  serveTeam,
  signInAs,
  signOut,
  teamMember,
} from "@/app/(platform)/teams/[teamId]/__tests__/place";
import {
  DESIGN,
  GENERAL,
  OPS,
  SECRET,
} from "@/app/(platform)/teams/__tests__/fixtures";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import {
  act,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";

import SettingsIntegrationsPage from "../page";

const LEGAL: TeamResponse = { ...SECRET, name: "Legal", is_member: true };

interface Served {
  teams?: TeamResponse[];
  areExpertsClosed?: boolean;
  /** The organization's, once they are answered. */
  people?: unknown[] | Promise<unknown[]>;
}

function openPage({
  teams = [GENERAL, DESIGN, LEGAL, OPS],
  areExpertsClosed = false,
  people,
}: Served = {}) {
  serveTeam();
  const askedExperts = vi.fn();
  server.use(
    getGetV1ListCredentialsMockHandler([
      {
        id: "mine-1",
        provider: "google",
        service: "google",
        type: "oauth2",
        title: NICHOLAS.email,
        username: NICHOLAS.email,
        scopes: null,
      },
      {
        id: "mine-2",
        provider: "github",
        service: "github",
        type: "api_key",
        title: "acme-release-bot",
        username: null,
        scopes: null,
      },
    ]),
    getGetV1ListProvidersMockHandler([
      {
        name: "hubspot",
        service: "hubspot",
        description: "CRM",
        supported_auth_types: ["api_key"],
      },
    ]),
    getGetV2ListChatConnectionsMockHandler200(),
    http.get("*/api/integrations/:provider/credentials", () =>
      HttpResponse.json([]),
    ),
    getGetV2ListWorkspacesMockHandler(teams),
    http.get("*/api/orgs/:orgId/workspaces/:teamId/members", () =>
      HttpResponse.json([
        teamMember(NADIA, { is_admin: true }),
        teamMember(GRACE),
        teamMember(LEE),
      ]),
    ),
    http.get("*/api/integrations/shared-credentials", ({ request }) => {
      const teamID = new URL(request.url).searchParams.get("team_id");
      return HttpResponse.json(
        teamID === DESIGN.id ? [STRIPE, GOOGLE, SLACK] : [SLACK],
      );
    }),
    http.get("*/api/orgs/:orgId/workspaces/:teamId/experts", () => {
      askedExperts();
      return areExpertsClosed
        ? HttpResponse.json({ detail: "Not here yet" }, { status: 403 })
        : HttpResponse.json({
            experts: [],
            permissions: {
              access: "team_member",
              can_manage: false,
              can_stop: false,
              can_chat: false,
            },
          });
    }),
  );
  if (people)
    server.use(
      http.get("*/api/orgs/:orgId/members", async () =>
        HttpResponse.json((await people) as object[]),
      ),
    );
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  render(<SettingsIntegrationsPage />, { queryClient });
  return { askedExperts, queryClient };
}

const section = async (name: string) =>
  within(await screen.findByRole("region", { name }));

describe("Whose each connection is", () => {
  afterEach(signOut);

  it("connects nothing for the organization once its plan has stopped, and says so once", async () => {
    signInAs(NICHOLAS);
    servePlanStopped("none");
    openPage();
    const acme = await section("Acme's");
    await waitFor(() =>
      expect(
        acme.getByRole("button", { name: "Connect for Acme" }),
      ).toHaveProperty("disabled", true),
    );
    await userEvent.hover(acme.getByTestId("read-only-reason"));
    expect((await screen.findByRole("tooltip")).textContent).toContain(
      "Starts when Acme has a plan",
    );
    await waitFor(() =>
      expect(screen.getAllByText(/nothing new can be connected/)).toHaveLength(
        1,
      ),
    );
    await userEvent.click(
      acme.getByRole("button", { name: "More for Slack, Acme workspace" }),
    );
    expect(
      await screen.findByRole("menuitem", {
        name: "Remove for everyone at Acme…",
      }),
    ).toBeDefined();
  });

  it("says that one's own are one's own, and what each is", async () => {
    signInAs(NICHOLAS);
    openPage();
    expect(
      await screen.findByText(
        "Only you can use these, and your own experts. A team's experts never do.",
      ),
    ).toBeDefined();
    expect(await screen.findByText("Signs in as you")).toBeDefined();
    expect(screen.getByText("A key")).toBeDefined();
  });

  it("lists the organization's, for its owner to change", async () => {
    signInAs(NICHOLAS);
    openPage();
    const acme = await section("Acme's");
    expect(
      (await acme.findByRole("listitem", { name: "Slack" })).textContent,
    ).toContain("Acme workspace · a key");
    expect(
      await acme.findByRole("button", { name: "Connect for Acme" }),
    ).toBeDefined();
    expect(acme.queryByText(/connect and remove these/)).toBeNull();

    await userEvent.click(
      acme.getByRole("button", { name: "More for Slack, Acme workspace" }),
    );
    await userEvent.click(
      await screen.findByRole("menuitem", {
        name: "Remove for everyone at Acme…",
      }),
    );
    expect(
      await screen.findByRole("dialog", { name: "Remove Slack from Acme?" }),
    ).toBeDefined();
  });

  it("tells a member who changes the organization's", async () => {
    signInAs(GRACE);
    openPage();
    const acme = await section("Acme's");
    expect(
      await acme.findByText("Nicholas and Elena connect and remove these."),
    ).toBeDefined();
    expect(acme.queryByRole("button")).toBeNull();
  });

  it("leads to each of the person's teams, with what it has", async () => {
    signInAs(ELENA);
    openPage();
    const teams = await section("Team connections");
    const design = await teams.findByRole("link", {
      name: /^Design\b.*Google, Stripe/,
    });
    expect(design.getAttribute("href")).toBe("/teams/team-design?tab=experts");
    expect(
      await teams.findByRole("link", {
        name: /^Legal\b.*Nothing connected yet$/,
      }),
    ).toBeDefined();
    expect(teams.getAllByRole("link")).toHaveLength(2);
  });

  it("leaves the teams out while their experts are closed for the account", async () => {
    signInAs(ELENA);
    const { askedExperts, queryClient } = openPage({ areExpertsClosed: true });
    await (await section("Acme's")).findByRole("listitem", { name: "Slack" });
    await waitFor(() => expect(askedExperts).toHaveBeenCalled());
    await waitFor(() => expect(queryClient.isFetching()).toBe(0));
    expect(
      screen.queryByRole("region", { name: "Team connections" }),
    ).toBeNull();
  });

  it("asks whose a new one is, and starts with the person", async () => {
    signInAs(NADIA);
    openPage({ teams: [GENERAL, { ...DESIGN, is_team_admin: true }] });
    await userEvent.click(
      (await screen.findAllByRole("button", { name: "Connect Service" }))[0],
    );
    const dialog = within(await screen.findByRole("dialog"));
    await userEvent.click(
      await dialog.findByRole("button", { name: /^HubSpot/ }),
    );
    const teams = within(
      await dialog.findByRole("radiogroup", { name: "Which team?" }),
    );
    expect(
      teams
        .getByRole("radio", { name: /^Just you/ })
        .getAttribute("aria-checked"),
    ).toBe("true");
    expect(teams.getByRole("radio", { name: /^Design/ })).toBeDefined();
    expect(dialog.getByRole("button", { name: "Save API key" })).toBeDefined();
  });

  it("waits for what the owner may do before it says that it's only theirs", async () => {
    signInAs(NICHOLAS);
    const people = Promise.withResolvers<unknown[]>();
    openPage({ teams: [GENERAL], people: people.promise });
    await userEvent.click(
      (await screen.findAllByRole("button", { name: "Connect Service" }))[0],
    );
    const dialog = within(await screen.findByRole("dialog"));
    await userEvent.click(
      await dialog.findByRole("button", { name: /^HubSpot/ }),
    );
    try {
      await dialog.findByRole("button", { name: "Save API key" });
      expect(dialog.queryByText("Only you will be able to use it.")).toBeNull();
    } finally {
      people.resolve([orgMember(NICHOLAS)]);
    }
    expect(await dialog.findByRole("radio", { name: /^Acme/ })).toBeDefined();
  });

  it("says who can, where that is a single person", async () => {
    signInAs(GRACE);
    openPage({
      people: [orgMember(ELENA), orgMember(GRACE)],
    });
    expect(
      await (
        await section("Acme's")
      ).findByText("Elena Petrova connects and removes these."),
    ).toBeDefined();
  });

  it("doesn't ask somebody who can connect for nobody else", async () => {
    signInAs(GRACE);
    openPage({ teams: [GENERAL, DESIGN] });
    await userEvent.click(
      (await screen.findAllByRole("button", { name: "Connect Service" }))[0],
    );
    const dialog = within(await screen.findByRole("dialog"));
    await userEvent.click(
      await dialog.findByRole("button", { name: /^HubSpot/ }),
    );
    expect(
      await dialog.findByText("Only you will be able to use it."),
    ).toBeDefined();
    expect(
      await dialog.findByText(
        /A team's admins connect for the team: Nadia Rahman for Design\./,
      ),
    ).toBeDefined();
    expect(dialog.queryByRole("radiogroup")).toBeNull();
  });

  it("keeps a half-typed key when the company opens, and asks whose it is then", async () => {
    signInAs(NADIA);
    const { orgs, activeOrgID } = useOrgTeamStore.getState();
    act(() => useOrgTeamStore.setState({ orgs: [], activeOrgID: null }));
    const askedOfNone = vi.fn();
    openPage({ teams: [GENERAL, { ...DESIGN, is_team_admin: true }] });
    server.use(
      http.get("*/api/orgs//*", () => {
        askedOfNone();
        return HttpResponse.json([]);
      }),
    );
    await userEvent.click(
      (await screen.findAllByRole("button", { name: "Connect Service" }))[0],
    );
    const dialog = within(await screen.findByRole("dialog"));
    await userEvent.click(
      await dialog.findByRole("button", { name: /^HubSpot/ }),
    );
    const key = await dialog.findByLabelText("API key", { selector: "input" });
    await userEvent.type(key, "half-a-k");
    expect(dialog.queryByText("Which team?")).toBeNull();
    expect(dialog.queryByText("Only you will be able to use it.")).toBeNull();

    act(() => useOrgTeamStore.setState({ orgs, activeOrgID }));
    expect(
      await dialog.findByRole("radiogroup", { name: "Which team?" }),
    ).toBeDefined();
    expect(
      dialog.getByLabelText("API key", { selector: "input" }),
    ).toHaveProperty("value", "half-a-k");
    expect(askedOfNone).not.toHaveBeenCalled();
  });
});
