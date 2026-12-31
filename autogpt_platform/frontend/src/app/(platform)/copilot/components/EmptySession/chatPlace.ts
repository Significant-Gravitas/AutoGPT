import type { Team } from "@/services/org-team/store";

/** Where a chat goes. `teamID` is null for the organization's home, and
 *  undefined while it isn't known. */
export interface ChatDestination {
  organizationID: string | null;
  teamID: string | null | undefined;
}

/** Where a new chat's workflows go: a team, or the organization's home. */
export interface ChatPlace {
  name: string;
  /** Null is the organization's home, which a link can lead to and nobody can
   *  pick. */
  team: Team | null;
}

/** The teams a chat can start in, one of them selected. */
export interface ChatPlaces {
  organizationName: string;
  teams: Team[];
  selected: Team;
}
