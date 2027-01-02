import { getGetTeamExpertMockHandler } from "@/app/api/__generated__/endpoints/experts/experts.msw";
import { getGetV1GetUserTimezoneMockHandler } from "@/app/api/__generated__/endpoints/auth/auth.msw";
import {
  getGetV2GetWorkspaceDetailsMockHandler,
  getGetV2ListOrganizationMembersMockHandler,
  getGetV2ListWorkspaceMembersMockHandler,
} from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import type { TeamExpertDetail } from "@/app/api/__generated__/models/teamExpertDetail";
import type { TeamExpertRoutine } from "@/app/api/__generated__/models/teamExpertRoutine";
import type { TeamExpertPermissions } from "@/app/api/__generated__/models/teamExpertPermissions";
import { server } from "@/mocks/mock-server";

// Maria, an expert of the team Design at Acme, read by Lee.

export const EXPERT_URL = "*/api/orgs/org-acme/workspaces/design/experts/maria";

const MARIA: TeamExpert = {
  id: "maria",
  organization_id: "org-acme",
  team_id: "design",
  created_at: new Date("2025-11-12T12:00:00Z"),
  created_by_user_id: "user-lee",
  source_template_id: "template-maria",
  name: "Maria",
  avatar_url: null,
  color: "",
  role: "Marketing",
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
  soul_version: "as-read",
  paused_at: null,
  setup_status: "ready",
  setup_failures: [],
};
export const MANAGER: TeamExpertPermissions = {
  access: "team_admin",
  can_manage: true,
  can_stop: true,
  can_chat: false,
};
export const MEMBER: TeamExpertPermissions = {
  access: "team_member",
  can_manage: false,
  can_stop: false,
  can_chat: false,
};

function person(id: string, name: string, isAdmin = false) {
  return {
    id,
    user_id: id,
    email: `${id}@example.com`,
    name,
    is_owner: false,
    is_admin: isAdmin,
    is_billing_manager: false,
    joined_at: new Date("2025-10-01T00:00:00Z"),
  };
}

export function serveExpert(
  permissions: TeamExpertPermissions = MANAGER,
  /** A function is asked anew for each read. */
  over: Partial<TeamExpert> | (() => Partial<TeamExpert>) = {},
  rest: Partial<TeamExpertDetail> = {},
) {
  server.use(
    getGetTeamExpertMockHandler(() => ({
      expert: { ...MARIA, ...(typeof over === "function" ? over() : over) },
      permissions,
      ...rest,
    })),
  );
}

/** Acme, Design and their people. */
export function serveTeam() {
  server.use(
    getGetV1GetUserTimezoneMockHandler({ timezone: "Europe/London" }),
    getGetV2ListOrganizationMembersMockHandler([
      { ...person("user-lee", "Lee Chen"), is_you: true },
      { ...person("nadia", "Nadia Rahman"), is_you: false },
    ]),
    getGetV2ListWorkspaceMembersMockHandler([
      person("nadia", "Nadia Rahman", true),
    ]),
    getGetV2GetWorkspaceDetailsMockHandler({
      id: "design",
      name: "Design",
      slug: null,
      description: null,
      is_default: false,
      join_policy: "OPEN",
      org_id: "org-acme",
      member_count: 5,
      is_member: true,
      created_at: new Date("2025-10-01T00:00:00Z"),
    }),
  );
}

export function routine(
  title: string,
  over: Partial<TeamExpertRoutine> = {},
): TeamExpertRoutine {
  return {
    id: title,
    expert_id: "maria",
    created_at: new Date("2026-12-01T00:00:00Z"),
    title,
    prompt: `Do the ${title.toLowerCase()}.`,
    crons: ["0 9 * * 1-5"],
    timezone: "Europe/London",
    run_at: null,
    asks: [],
    from_roster: false,
    enabled: true,
    responsible_user_id: "user-lee",
    connection_ids: [],
    stopped_by: null,
    version: "v1",
    ...over,
  };
}
