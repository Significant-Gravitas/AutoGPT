import type { OrgResponse } from "@/app/api/__generated__/models/orgResponse";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";

import type { Org, Team } from "./store";
import { resolveOrgAvatarUrl } from "./avatar";

export type TeamFields = Pick<
  TeamResponse,
  "id" | "name" | "slug" | "is_default" | "join_policy" | "org_id"
>;

export function normalizeOrg(org: OrgResponse): Org {
  return {
    id: org.id,
    name: org.name,
    slug: org.slug,
    avatarUrl: resolveOrgAvatarUrl(org.avatar_url ?? null),
    isPersonal: org.is_personal,
    memberCount: org.member_count,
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
  };
}
