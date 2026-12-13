import { Key, storage } from "@/services/storage/local-storage";
import { create } from "zustand";

export interface Org {
  id: string;
  name: string;
  slug: string;
  avatarUrl: string | null;
  isPersonal: boolean;
  memberCount: number;
}

export interface Team {
  id: string;
  name: string;
  slug: string | null;
  isDefault: boolean;
  joinPolicy: string;
  orgId: string;
}

interface OrgTeamState {
  activeOrgID: string | null;
  activeTeamID: string | null;
  orgs: Org[];
  teams: Team[];
  isLoaded: boolean;
  // Goes up each time an organization gives way to another (or is closed),
  // never as the first one opens: what rebuilds the parts of the app that
  // belong to one organization.
  switchCount: number;
  // The caller's own personal organization, as the server names it (`GET
  // /api/orgs/default`), once it has answered. Never picked from the list,
  // which can hold someone else's personal organization too.
  personalOrgID: string | null;
  // A lost organization closed before the personal one was named: requests
  // go out with no organization until it is, then it opens.
  awaitingPersonalOrg: boolean;

  setActiveOrg(orgID: string): void;
  setActiveTeam(teamID: string | null): void;
  setOrgs(orgs: Org[]): void;
  setTeams(teams: Team[]): void;
  setLoaded(loaded: boolean): void;
  // The caller's own personal organization and its default team, as the server
  // gave them, in one update. Saves nothing: without organizations there is no
  // choice to remember.
  setPersonalScope(org: Org, team: Team): void;
  // Closes the open workspace and leaves the saved choice alone: requests go
  // out with no organization (the personal workspace) until the next opens.
  dropScope(): void;
  // The server refused the open team organization: the caller was removed
  // from it, or it was deleted. In one update, before any other request can
  // name it, it closes and the list drops it; the caller's own personal
  // organization opens and is saved in its place, or, until the server has
  // named that, requests go out with none. A refusal for an organization
  // already left, or for the personal one, changes nothing.
  loseOrg(orgID: string): void;
  // Records the caller's own personal organization, and opens it if a lost
  // organization left the app waiting for it.
  setPersonalOrgID(orgID: string): void;
  clearContext(): void;
}

// Whether it had loaded or not: a second switch before the first loaded still
// leaves state behind that belongs to the organization in between.
function countSwitch(state: OrgTeamState, orgID: string | null) {
  const replacesOrg = state.activeOrgID !== null && state.activeOrgID !== orgID;
  return replacesOrg ? state.switchCount + 1 : state.switchCount;
}

export const useOrgTeamStore = create<OrgTeamState>((set, get) => ({
  // Empty until the server confirms a workspace for this user, on the server
  // and in the browser alike. OrgTeamProvider reads the saved organization
  // only once the server has listed it.
  activeOrgID: null,
  activeTeamID: null,
  orgs: [],
  teams: [],
  isLoaded: false,
  switchCount: 0,
  personalOrgID: null,
  awaitingPersonalOrg: false,

  setActiveOrg(orgID: string) {
    storage.set(Key.ACTIVE_ORG, orgID);
    set((state) => ({
      activeOrgID: orgID,
      activeTeamID: null,
      teams: [],
      isLoaded: false,
      switchCount: countSwitch(state, orgID),
      awaitingPersonalOrg: false,
    }));
    storage.clean(Key.ACTIVE_TEAM);
  },

  setActiveTeam(teamID: string | null) {
    if (teamID) {
      storage.set(Key.ACTIVE_TEAM, teamID);
    } else {
      storage.clean(Key.ACTIVE_TEAM);
    }
    set({ activeTeamID: teamID });
  },

  setOrgs(orgs: Org[]) {
    set({ orgs });
  },

  setTeams(teams: Team[]) {
    set({ teams });
  },

  setLoaded(loaded: boolean) {
    set({ isLoaded: loaded });
  },

  setPersonalScope(org: Org, team: Team) {
    set((state) => ({
      activeOrgID: org.id,
      activeTeamID: team.id,
      orgs: [org],
      teams: [team],
      isLoaded: true,
      switchCount: countSwitch(state, org.id),
      personalOrgID: org.id,
      awaitingPersonalOrg: false,
    }));
  },

  dropScope() {
    set((state) => ({
      activeOrgID: null,
      activeTeamID: null,
      orgs: [],
      teams: [],
      isLoaded: false,
      switchCount: countSwitch(state, null),
      awaitingPersonalOrg: false,
    }));
  },

  loseOrg(orgID: string) {
    const state = get();
    if (state.activeOrgID !== orgID || !isTeamOrgActive(state)) return;
    const personalID = state.personalOrgID;
    if (personalID) storage.set(Key.ACTIVE_ORG, personalID);
    else storage.clean(Key.ACTIVE_ORG);
    storage.clean(Key.ACTIVE_TEAM);
    set({
      activeOrgID: personalID,
      activeTeamID: null,
      orgs: state.orgs.filter((org) => org.id !== orgID),
      teams: [],
      // Its teams load next. Until it is named, requests go out with no
      // organization, which the server answers from the caller's own, so
      // nothing waits.
      isLoaded: personalID === null,
      awaitingPersonalOrg: personalID === null,
      switchCount: countSwitch(state, personalID),
    });
  },

  setPersonalOrgID(orgID: string) {
    if (!get().awaitingPersonalOrg) {
      set({ personalOrgID: orgID });
      return;
    }
    storage.set(Key.ACTIVE_ORG, orgID);
    set({
      personalOrgID: orgID,
      activeOrgID: orgID,
      activeTeamID: null,
      teams: [],
      isLoaded: false,
      awaitingPersonalOrg: false,
    });
  },

  // Signing out isn't a switch: switchCount stays, so the subtrees keyed on it
  // aren't rebuilt, and each provider under them drops a signed-out user's
  // state itself, as CredentialsProvider's logged-out branch does.
  clearContext() {
    storage.clean(Key.ACTIVE_ORG);
    storage.clean(Key.ACTIVE_TEAM);
    set({
      activeOrgID: null,
      activeTeamID: null,
      orgs: [],
      teams: [],
      isLoaded: false,
      personalOrgID: null,
      awaitingPersonalOrg: false,
    });
  },
}));

interface ActiveOrgScope {
  activeOrgID: string | null;
  orgs: { id: string; isPersonal: boolean }[];
}

// Teams are a team organization's: a personal organization keeps everything
// in its one default team.
export function isTeamOrgActive(state: ActiveOrgScope): boolean {
  return state.orgs.some(
    (org) => org.id === state.activeOrgID && !org.isPersonal,
  );
}
