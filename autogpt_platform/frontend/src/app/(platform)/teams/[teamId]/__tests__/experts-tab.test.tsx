import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import type { TeamExpertPermissions } from "@/app/api/__generated__/models/teamExpertPermissions";
import type { TeamMemberResponse } from "@/app/api/__generated__/models/teamMemberResponse";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { server } from "@/mocks/mock-server";
import { render, screen, within } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";

import { DESIGN, GENERAL, ORG_ID } from "../../__tests__/fixtures";
import TeamPlacePage from "../page";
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

const MANAGES: TeamExpertPermissions = {
  access: "team_admin",
  can_manage: true,
  can_stop: true,
  can_chat: false,
};
const READS: TeamExpertPermissions = {
  access: "team_member",
  can_manage: false,
  can_stop: false,
  can_chat: false,
};

function teamExpert(
  name: string,
  fields: Partial<TeamExpert> = {},
): TeamExpert {
  return {
    id: `expert-${name}`,
    organization_id: ORG_ID,
    team_id: DESIGN.id,
    created_at: new Date("2026-12-01T10:00:00Z"),
    created_by_user_id: null,
    source_template_id: null,
    name,
    avatar_url: null,
    color: "blue",
    role: "Research",
    job_title: null,
    tagline: null,
    bio: null,
    categories: [],
    identity: "",
    voice_preferences: "",
    boundaries: "",
    workflows: [],
    budgets: null,
    connected_providers: [],
    autopilot_mode: null,
    paused_at: null,
    setup_status: "ready",
    setup_failures: [],
    ...fields,
  };
}

const MARIA = teamExpert("Maria", { job_title: "SEO Content Manager" });
const QUINN = teamExpert("Quinn", {
  job_title: "Bookkeeper",
  paused_at: new Date("2026-12-20T10:00:00Z"),
});

interface Served {
  experts?: TeamExpert[];
  permissions?: TeamExpertPermissions;
  team?: TeamResponse;
  members?: TeamMemberResponse[];
}

async function openTab({
  experts = [MARIA, QUINN],
  permissions = MANAGES,
  team,
  members,
}: Served = {}) {
  serveTeam({ team, members });
  server.use(
    http.get("*/api/orgs/:orgId/workspaces/:teamId/experts", () =>
      HttpResponse.json({ experts, permissions }),
    ),
  );
  render(<TeamPlacePage />);
  await userEvent.click(await screen.findByRole("tab", { name: "Experts" }));
}

const rows = async () =>
  (await screen.findAllByRole("listitem")).map((row) => row.textContent);

describe("A team's Experts tab", () => {
  beforeEach(() => signInAs(NADIA));
  afterEach(signOut);

  it("lists the team's experts, with what each does and whether it is paused", async () => {
    await openTab();
    const section = within(
      await screen.findByRole("region", { name: "Design's experts" }),
    );
    expect(await rows()).toEqual([
      expect.stringMatching(/MariaSEO Content ManagerChat not ready yet$/),
      expect.stringMatching(/QuinnBookkeeper· PausedChat not ready yet$/),
    ]);
    expect(
      section.getByRole("heading", { name: "Design's experts" }),
    ).toBeDefined();
    expect(section.getByText("2")).toBeDefined();
    expect(
      section.getByText(
        "Everyone in Design sees these. They work with Design's connections.",
      ),
    ).toBeDefined();
    expect(section.queryByText(/manages/)).toBeNull();
    expect(
      section
        .getByRole("link", { name: "All the experts you can use" })
        .getAttribute("href"),
    ).toBe("/experts");
  });

  it("tells a member who manages them", async () => {
    signInAs(GRACE);
    await openTab({ permissions: READS });
    expect(
      await screen.findByText("Nadia Rahman manages Design's experts."),
    ).toBeDefined();
  });

  it("names several who do by their first names", async () => {
    signInAs(GRACE);
    await openTab({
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
    await openTab({ experts: [], permissions: READS });
    expect(
      await screen.findByRole("heading", { name: "Design has no experts yet" }),
    ).toBeDefined();
    expect(
      await screen.findByText("Nadia Rahman manages Design's experts."),
    ).toBeDefined();
    expect(
      screen.getByRole("link", { name: "All the experts you can use" }),
    ).toBeDefined();
  });

  it("says that General can't have one", async () => {
    await openTab({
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
    await openTab({ team: { ...DESIGN, name }, permissions: READS });
    expect(
      await screen.findByRole("region", { name: "The team's experts" }),
    ).toBeDefined();
    expect(
      await screen.findByText(
        "Everyone in the team sees these. They work with the team's connections.",
      ),
    ).toBeDefined();
    expect(
      await screen.findByText("Nadia Rahman manages this team's experts."),
    ).toBeDefined();
  });

  it("can be asked again when it doesn't load", async () => {
    let isDown = true;
    serveTeam();
    server.use(
      http.get("*/api/orgs/:orgId/workspaces/:teamId/experts", () =>
        isDown
          ? HttpResponse.json({ detail: "Down" }, { status: 400 })
          : HttpResponse.json({ experts: [MARIA], permissions: MANAGES }),
      ),
    );
    render(<TeamPlacePage />);
    await userEvent.click(await screen.findByRole("tab", { name: "Experts" }));
    const alert = within(await screen.findByRole("alert"));
    expect(alert.getByText("We couldn't load Design's experts.")).toBeDefined();
    isDown = false;
    await userEvent.click(alert.getByRole("button", { name: "Try again" }));
    expect(
      await screen.findByRole("listitem", { name: "Maria" }),
    ).toBeDefined();
  });
});
