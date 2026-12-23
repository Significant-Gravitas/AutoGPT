import { CreateSurface } from "@/components/contextual/TeamPicker/helpers";
import type { Team } from "@/services/org-team/store";
import { Key, storage } from "@/services/storage/local-storage";

type FirstVisitPlace = "organization" | "general";

// Where a new chat starts until its person picks a place on Home. Change it to
// "general" to start in the team everyone is in; a place they picked still wins.
export const FIRST_VISIT_PLACE: FirstVisitPlace = "organization";

export function getFirstVisitTeamID(teams: Team[], place: FirstVisitPlace) {
  if (place === "organization") return null;
  return teams.find((team) => team.isDefault)?.id ?? null;
}

// `getLastUsedTeam` answers null both for "never picked" and for "picked the
// organization", so this looks for the stored choice itself.
export function hasPickedPlace(orgID: string | null) {
  const saved = storage.get(Key.CREATE_SURFACE_TEAMS);
  if (!orgID || !saved) return false;
  try {
    return `${orgID}:${CreateSurface.Copilot}` in JSON.parse(saved);
  } catch {
    return false;
  }
}
