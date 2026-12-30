import { useListExpertIdentities } from "@/app/api/__generated__/endpoints/experts/experts";
import type { ExpertIdentity as ApiIdentity } from "@/app/api/__generated__/models/expertIdentity";
import type { ExpertIdentity, ExpertIdentityMap } from "../../useExpertMap";

const NO_TEAM: ApiIdentity[] = [];

/** Everyone the person has hired, for faces and names on task cards and
 *  for "Give it to someone else". Asked for only while tasks are on. */
export function useTaskTeam(enabled: boolean) {
  const { data } = useListExpertIdentities({
    query: {
      enabled,
      select: (response) =>
        response.status === 200 ? response.data : undefined,
    },
  });
  const people = (data ?? NO_TEAM).map(toIdentity);
  const roster: ExpertIdentityMap = new Map(
    people.map((person) => [person.id, person]),
  );
  return { roster, team: people.filter((person) => !person.isArchived) };
}

function toIdentity(expert: ApiIdentity): ExpertIdentity {
  return {
    id: expert.id,
    name: expert.name,
    avatarUrl: expert.avatar_url ?? null,
    color: expert.color ?? null,
    role: expert.role,
    jobTitle: expert.job_title ?? null,
    isArchived: expert.is_archived,
    readOnlyReason: expert.is_archived ? "fired" : null,
  };
}
