import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import type { TeamExpertPermissions } from "@/app/api/__generated__/models/teamExpertPermissions";
import type { TeamMemberResponse } from "@/app/api/__generated__/models/teamMemberResponse";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { server } from "@/mocks/mock-server";
import { screen, waitFor, within } from "@/tests/integrations/test-utils";
import { MARKETPLACE_EXPERTS_HREF } from "@/lib/constants";
import { useHireTargetStore } from "@/services/experts/hire-target";
import { getTeamExpertsHref } from "@/services/experts/team-expert-href";
import userEvent from "@testing-library/user-event";

import { DESIGN, GENERAL, ORG_ID } from "../../__tests__/fixtures";
import {
  MANAGES,
  MARIA,
  QUINN,
  READS,
  renderExpertsTab,
  servePlanStopped,
  serveTeamExperts,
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

vi.mock("next/navigation", async (importOriginal) => ({
  ...(await importOriginal<typeof import("next/navigation")>()),
  useParams: () => ({ teamId: "team-design" }),
  useRouter: () => ({ push: vi.fn(), replace: vi.fn(), prefetch: vi.fn() }),
  usePathname: () => "/teams/team-design",
  useSearchParams: () => new URLSearchParams(),
}));

interface Served {
  experts?: TeamExpert[];
  permissions?: TeamExpertPermissions;
  team?: TeamResponse;
  members?: TeamMemberResponse[];
}

function openTab({
  experts = [MARIA, QUINN],
  permissions = MANAGES,
  team,
  members,
}: Served = {}) {
  serveTeam({ team, members });
  serveTeamExperts({ experts, permissions });
  renderExpertsTab();
}

const rows = async () =>
  (await screen.findAllByRole("listitem")).map((row) => row.textContent);

describe("A team's Experts tab", () => {
  beforeEach(() => signInAs(NADIA));
  afterEach(signOut);

  it("lists the team's experts, with what each does and whether it is paused", async () => {
    openTab();
    const section = within(
      await screen.findByRole("region", { name: "Design's experts" }),
    );
    expect(await rows()).toEqual([
      expect.stringMatching(
        /MariaSEO Content ManagerNo connections yetChat not ready yet$/,
      ),
      expect.stringMatching(
        /QuinnBookkeeper· PausedNo connections yetChat not ready yet$/,
      ),
    ]);
    expect(
      section.getByRole("heading", { name: "Design's experts" }),
    ).toBeDefined();
    expect(section.getByText("2")).toBeDefined();
    expect(
      section.getByText(
        /^Everyone in Design sees these\. They work with Design's connections\./,
      ),
    ).toBeDefined();
    expect(section.queryByText(/manages/)).toBeNull();
    expect(
      section
        .getByRole("link", { name: "All the experts you can use" })
        .getAttribute("href"),
    ).toBe("/experts");
  });

  it("leads from an expert to its own page", async () => {
    openTab();
    const page = await screen.findByRole("link", { name: "Maria" });
    expect(page.getAttribute("href")).toBe(
      `/teams/${MARIA.team_id}/experts/${MARIA.id}`,
    );
    expect(
      screen.getByRole("link", { name: "Quinn" }).getAttribute("href"),
    ).toBe(`/teams/${QUINN.team_id}/experts/${QUINN.id}`);
    expect(getTeamExpertsHref(MARIA.team_id)).toBe(
      `/teams/${MARIA.team_id}?tab=experts`,
    );
  });

  it("tells a member who manages them", async () => {
    signInAs(GRACE);
    openTab({ permissions: READS });
    expect(
      await screen.findByText("Nadia Rahman manages Design's experts."),
    ).toBeDefined();
  });

  it("names several who do by their first names", async () => {
    signInAs(GRACE);
    openTab({
      permissions: READS,
      members: [
        teamMember(NADIA, { is_admin: true }),
        teamMember(LEE, { is_admin: true }),
        teamMember(GRACE),
      ],
    });
    expect(
      await screen.findByText("Nadia and Lee manage Design's experts."),
    ).toBeDefined();
  });

  it("says when a team has none, and to a member who could change that", async () => {
    signInAs(GRACE);
    openTab({ experts: [], permissions: READS });
    expect(
      await screen.findByRole("heading", { name: "Design has no experts yet" }),
    ).toBeDefined();
    expect(
      await screen.findByText("Nadia Rahman manages Design's experts."),
    ).toBeDefined();
    expect(screen.queryByText("Hire expert")).toBeNull();
    expect(
      screen.getByRole("link", { name: "All the experts you can use" }),
    ).toBeDefined();
  });

  it("lets whoever manages them hire the first one for the team", async () => {
    openTab({ experts: [] });
    expect(
      await screen.findByText("Hire one and everyone in Design will see it."),
    ).toBeDefined();
    const hire = screen.getByRole("link", { name: "Hire expert" });
    expect(hire.getAttribute("href")).toBe(MARKETPLACE_EXPERTS_HREF);
    await userEvent.click(hire);
    expect(useHireTargetStore.getState().chosen).toEqual({
      orgID: ORG_ID,
      ids: [DESIGN.id],
    });
  });

  it("hires nobody while the plan has ended", async () => {
    servePlanStopped();
    openTab({ experts: [], team: { ...DESIGN, is_team_admin: true } });
    await waitFor(() =>
      expect(
        screen.getByRole("button", { name: "Hire expert" }),
      ).toHaveProperty("disabled", true),
    );
    // Connecting is off too, with its own sentence and no link.
    expect(
      await screen.findByRole("button", { name: "Connect for Design" }),
    ).toHaveProperty("disabled", true);
    expect(
      screen.getByText(/so nothing new can be connected until it's renewed\./),
    ).toBeDefined();
    // One line, by the button that is off.
    expect(
      await screen.findByText(/^Acme's plan ended on .+\. It's read-only/),
    ).toBeDefined();
  });

  it("says that General can't have one", async () => {
    openTab({
      experts: [],
      team: { ...GENERAL, id: DESIGN.id },
    });
    expect(
      await screen.findByText(
        /^General has no experts yet\. An expert for everyone at .+ is not possible yet\.$/,
      ),
    ).toBeDefined();
  });

  it("leaves a long name out of its sentences", async () => {
    const name = "International Partnerships and Alliances";
    signInAs(GRACE);
    openTab({ team: { ...DESIGN, name }, permissions: READS });
    expect(
      await screen.findByRole("region", { name: "The team's experts" }),
    ).toBeDefined();
    expect(
      await screen.findByText(
        /^Everyone in the team sees these\. They work with the team's connections\./,
      ),
    ).toBeDefined();
    expect(
      await screen.findByText("Nadia Rahman manages the team's experts."),
    ).toBeDefined();
  });

  it("can be asked again when it doesn't load", async () => {
    let isDown = true;
    serveTeam();
    serveTeamExperts();
    server.use(
      http.get("*/api/orgs/:orgId/workspaces/:teamId/experts", () =>
        isDown
          ? HttpResponse.json({ detail: "Down" }, { status: 400 })
          : HttpResponse.json({ experts: [MARIA], permissions: MANAGES }),
      ),
    );
    renderExpertsTab();
    const alert = within(await screen.findByRole("alert"));
    expect(alert.getByText("Couldn't load Design's experts.")).toBeDefined();
    isDown = false;
    await userEvent.click(alert.getByRole("button", { name: "Try again" }));
    expect(
      await screen.findByRole("listitem", { name: "Maria" }),
    ).toBeDefined();
  });

  it("never shows for a moment where it is closed", async () => {
    let answer = () => {};
    const answered = new Promise<void>((resolve) => {
      answer = resolve;
    });
    serveTeam();
    server.use(
      http.get("*/api/orgs/:orgId/workspaces/:teamId/experts", async () => {
        await answered;
        return HttpResponse.json({ experts: [], permissions: READS });
      }),
    );
    renderExpertsTab("");
    await screen.findByRole("tab", { name: "Chats" });
    expect(screen.queryByRole("tab", { name: "Experts" })).toBeNull();
    answer();
    expect(await screen.findByRole("tab", { name: "Experts" })).toBeDefined();
  });

  it("isn't there while teams' experts are closed for the account", async () => {
    serveTeam();
    server.use(
      http.get("*/api/orgs/:orgId/workspaces/:teamId/experts", () =>
        HttpResponse.json({ detail: "Not here yet" }, { status: 403 }),
      ),
    );
    renderExpertsTab();
    const chats = await screen.findByRole("tab", { name: "Chats" });
    await waitFor(() =>
      expect(screen.queryByRole("tab", { name: "Experts" })).toBeNull(),
    );
    expect(chats.getAttribute("aria-selected")).toBe("true");
  });
});
