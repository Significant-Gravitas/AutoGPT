import type { Team } from "@/services/org-team/store";

/** Where a chat goes. `teamID` is null for the organization's home, and
 *  undefined while it isn't known. */
export interface ChatDestination {
  organizationID: string | null;
  teamID: string | null | undefined;
}

/** Somewhere a new chat can start: a team, or the organization with no team. */
export interface ChatPlace {
  /** Null is the organization's home. */
  teamID: string | null;
  name: string;
  kind: "organization" | "general" | "private" | "open";
  /** Null is the organization's home. */
  team: Team | null;
}

/** Everywhere in an organization a chat can start, one of them selected. */
export interface ChatPlaces {
  organization: ChatPlace;
  teams: ChatPlace[];
  selected: ChatPlace;
}
