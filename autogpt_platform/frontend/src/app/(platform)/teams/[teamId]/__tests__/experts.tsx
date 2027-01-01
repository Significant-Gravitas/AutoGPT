import { QueryClient } from "@tanstack/react-query";
import { http, HttpResponse } from "msw";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";

import {
  getGetV2GetOrganizationPlanMockHandler,
  getGetV2GetOrganizationPlanResponseMock,
} from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import { getGetPlatformConfigMockHandler } from "@/app/api/__generated__/endpoints/platform-config/platform-config.msw";
import type { SharedCredentialMeta } from "@/app/api/__generated__/models/sharedCredentialMeta";
import type { SignInScopes } from "@/app/api/__generated__/models/signInScopes";
import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import type { TeamExpertPermissions } from "@/app/api/__generated__/models/teamExpertPermissions";
import { server } from "@/mocks/mock-server";
import { render } from "@/tests/integrations/test-utils";

import { DESIGN, ORG_ID } from "../../__tests__/fixtures";
import TeamPlacePage from "../page";

export const MANAGES: TeamExpertPermissions = {
  access: "team_admin",
  can_manage: true,
  can_stop: true,
  can_chat: false,
};
export const READS: TeamExpertPermissions = {
  access: "team_member",
  can_manage: false,
  can_stop: false,
  can_chat: false,
};

export function teamExpert(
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
    soul_version: "as-read",
    autopilot_mode: null,
    paused_at: null,
    setup_status: "ready",
    setup_failures: [],
    ...fields,
  };
}

export const MARIA = teamExpert("Maria", { job_title: "SEO Content Manager" });
export const QUINN = teamExpert("Quinn", {
  job_title: "Bookkeeper",
  paused_at: new Date("2026-12-20T10:00:00Z"),
});

export function connection(
  id: string,
  provider: string,
  fields: Partial<SharedCredentialMeta> = {},
): SharedCredentialMeta {
  return {
    id,
    provider,
    service: provider,
    type: "api_key",
    title: null,
    scopes: null,
    username: null,
    host: null,
    owner_type: "TEAM",
    team_id: DESIGN.id,
    ...fields,
  };
}

export const STRIPE = connection("stripe-1", "stripe", {
  title: "Acme payments",
});
export const GOOGLE = connection("google-1", "google", {
  type: "oauth2",
  username: "design@acme.test",
});
export const SLACK = connection("slack-1", "slack", {
  title: "Acme workspace",
  owner_type: "ORG",
  team_id: null,
});

interface ServedExperts {
  experts?: TeamExpert[];
  permissions?: TeamExpertPermissions;
  connections?: SharedCredentialMeta[];
  // By expert, the ids of the connections it uses.
  uses?: Record<string, string[]>;
  // Of every expert: a title, and the ids of the connections it may use.
  routines?: Record<string, string[]>;
  // What a sign-in for the team asks each service for.
  asks?: SignInScopes[];
}

/** The team's experts and connections as the server answers for them. Gives
 *  back what was switched, in order. */
export function serveTeamExperts({
  experts = [MARIA, QUINN],
  permissions = MANAGES,
  connections = [],
  uses = {},
  routines = {},
  asks = [],
}: ServedExperts = {}) {
  const used: Record<string, string[]> = { ...uses };
  const routinesNow = { ...routines };
  const switched: [string, "on" | "off"][] = [];
  const usedBy = (expertID: string) =>
    connections.filter(({ id }) => used[expertID]?.includes(id));
  const expertPath =
    "*/api/orgs/:orgId/workspaces/:teamId/experts/:expertId/connections";
  const listFor = (expertID: string) =>
    HttpResponse.json({
      permissions,
      connections: usedBy(expertID).map((each) => ({
        ...each,
        owner: each.team_id ? "team" : "organization",
      })),
    });
  server.use(
    http.get("*/api/orgs/:orgId/workspaces/:teamId/experts", () =>
      HttpResponse.json({
        experts: experts.map((expert) => ({
          ...expert,
          connected_providers: used[expert.id]
            ? usedBy(expert.id).map(({ provider }) => provider)
            : expert.connected_providers,
        })),
        permissions,
      }),
    ),
    http.get("*/api/integrations/shared-credentials", () =>
      HttpResponse.json(connections),
    ),
    http.get("*/api/integrations/shared-credentials/sign-in-scopes", () =>
      HttpResponse.json(asks),
    ),
    http.get("*/api/orgs/:orgId/workspaces/:teamId/experts/:id/routines", () =>
      HttpResponse.json({
        permissions,
        routines: Object.entries(routinesNow).map(([title, ids]) => ({
          id: title,
          title,
          connection_ids: ids,
        })),
      }),
    ),
    http.get(expertPath, ({ params }) => listFor(String(params.expertId))),
    http.post(expertPath, async ({ params, request }) => {
      const { credential_id: id } = (await request.json()) as {
        credential_id: string;
      };
      const expertID = String(params.expertId);
      switched.push([id, "on"]);
      used[expertID] = [...(used[expertID] ?? []), id];
      return listFor(expertID);
    }),
    http.delete(`${expertPath}/:id`, ({ params }) => {
      const expertID = String(params.expertId);
      switched.push([String(params.id), "off"]);
      used[expertID] = (used[expertID] ?? []).filter((id) => id !== params.id);
      // As the server does; giving it back to the expert doesn't undo it.
      for (const title of Object.keys(routinesNow))
        routinesNow[title] = routinesNow[title].filter(
          (id) => id !== params.id,
        );
      return new HttpResponse(null, { status: 204 });
    }),
  );
  return switched;
}

/** The team's page, open on its experts. */
export function renderExpertsTab(search = "?tab=experts") {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  render(
    <NuqsTestingAdapter searchParams={search} hasMemory>
      <TeamPlacePage />
    </NuqsTestingAdapter>,
    { queryClient },
  );
  return queryClient;
}

/** Acme's plan stopped: nothing new can be connected. */
export function servePlanStopped(state: "ended" | "none" = "ended") {
  server.use(
    getGetPlatformConfigMockHandler({ payment_enabled: true }),
    getGetV2GetOrganizationPlanMockHandler(
      getGetV2GetOrganizationPlanResponseMock({
        state,
        ends_at: state === "ended" ? new Date("2026-12-21T00:00:00Z") : null,
        full_access_until: null,
        can_renew: true,
      }),
    ),
  );
}
