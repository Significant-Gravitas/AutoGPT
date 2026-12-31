import type { OrgResponse } from "@/app/api/__generated__/models/orgResponse";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";

import type { Org, Team } from "./store";
import { resolveOrgAvatarUrl } from "./avatar";

export type TeamFields = Pick<
  TeamResponse,
  "id" | "name" | "slug" | "is_default" | "join_policy" | "org_id"
> & {
  member_count?: number | null;
  // The API client turns times into Dates; a plain fetch leaves them strings.
  last_used_at?: Date | string | null;
};

export function normalizeOrg(org: OrgResponse): Org {
  return {
    id: org.id,
    name: org.name,
    slug: org.slug,
    avatarUrl: resolveOrgAvatarUrl(org.avatar_url ?? null),
    isPersonal: org.is_personal,
    memberCount: org.member_count,
    createdAt: org.created_at,
    companyWorkflowManagers: org.company_workflow_managers,
  };
}

export function normalizeTeam(team: TeamFields): Team {
  return {
    id: team.id,
    name: team.name,
    slug: team.slug,
    isDefault: team.is_default,
    joinPolicy: team.join_policy,
    orgId: team.org_id,
    memberCount: team.member_count ?? null,
    lastUsedAt: toTime(team.last_used_at),
  };
}

function toTime(value: Date | string | null | undefined) {
  if (value === null || value === undefined) return null;
  const time = new Date(value).getTime();
  return Number.isNaN(time) ? null : time;
}
