import { Key, storage } from "@/services/storage/local-storage";
import { create } from "zustand";

import {
  clearLastOrganization,
  forgetLastOrganization,
  keepLastOrganization,
} from "./last-organization";
import { listOpenedTeam, listTeams } from "./team-order";

export interface Org {
  id: string;
  name: string;
  slug: string;
  avatarUrl: string | null;
  isPersonal: boolean;
  memberCount: number;
  createdAt?: Date | string;
}

export interface Team {
  id: string;
  name: string;
  slug: string | null;
  isDefault: boolean;
  joinPolicy: string;
  orgId: string;
  // Absent when the server didn't say.
  memberCount?: number | null;
  // When the person last used it, else when they joined it, in milliseconds;
  // absent or null when the server doesn't say.
  lastUsedAt?: number | null;
}

/** An organization the person is no longer in. */
export interface LostOrg {
  // Null where the browser kept no name.
  name: string | null;
  isDeleted: boolean;
  // It was open on this page, which was the organization's.
  wasOpen: boolean;
}

interface OrgTeamState {
  activeOrgID: string | null;
  activeTeamID: string | null;
  orgs: Org[];
  teams: Team[];
  // The teams the sidebar lists after General, in order (`team-order.ts`):
  // worked out when the team list arrives, then held for the visit. Null
  // while it loads.
  listedTeamIDs: string[] | null;
  // The team whose use this page load last sent the server, in the open
  // organization (`team-use.ts`): a use of it again sends nothing. Null until
  // one is sent, and again when another organization opens.
  lastSentTeamUse: string | null;
  // The organization's teams have loaded too (or failed to).
  isLoaded: boolean;
  // The active organization is the server's own answer and nothing cached
  // before it opened is left, so requests may name it, though its teams are
  // still loading. Read it through `isWorkspaceOpen`.
  isOrgOpen: boolean;
  // The page a switch is leaving for Home, until another page opens. It must
  // not load the new organization's data, which would hold up Home's own
  // scripts, nor write to the URL, which would cancel the navigation.
  leavingPath: string | null;
  // The page that was open when an organization gave way to another (left,
  // lost or switched from there), until another page opens.
  orgLeftOn: string | null;
  // Goes up each time an organization gives way to another (or is closed),
  // never as the first one opens: what rebuilds the parts of the app that
  // belong to one organization.
  switchCount: number;
  // Goes up each time someone asks to load the organizations again.
  lookupRetries: number;
  // Goes up each time someone asks to load the open organization's teams again.
  // `useMemberTeams`, which loads them, also says that they are loading: where
  // it is off, nothing would ever end that.
  teamRetries: number;
  // The caller's own personal organization, as the server names it (`GET
  // /api/orgs/default`), once it has answered. Never picked from the list,
  // which can hold someone else's personal organization too.
  personalOrgID: string | null;
  // A lost organization closed before the personal one was named: requests
  // go out with no organization until it is, then it opens.
  awaitingPersonalOrg: boolean;
  // The personal organization is missed by a screen that lists places, so the
  // provider asks the server for it, once however often it is missed.
  missesPersonalOrg: boolean;
  // The server was asked for it and couldn't say, until it is asked again.
  personalOrgFailed: boolean;
  // The person's own place is open only because nobody could say whether
  // organizations are on: "waiting" until somebody does and the list of
  // organizations has come, "failed" when that couldn't be loaded. A page of an
  // organization waits with it, and then opens the one they had open last.
  standIn: "waiting" | "failed" | null;
  // The organization the person has lost, while it was open or since, until
  // they have been told.
  lostOrg: LostOrg | null;

  // `leavingPath`: the page a switch leaves for Home, if it isn't Home.
  setActiveOrg(orgID: string, leavingPath?: string | null): void;
  // `pathname` is the page now open: a switch that was leaving another has
  // left it.
  arriveAt(pathname: string | null): void;
  setActiveTeam(teamID: string | null): void;
  setOrgs(orgs: Org[]): void;
  setTeams(teams: Team[]): void;
  // The person used one of their teams just now (`team-use.ts`): it becomes
  // their newest, and the sidebar lists it if it didn't.
  recordTeamUse(teamID: string, at: number): void;
  // `team-use.ts` is sending the server a use of this team: another use of
  // it sends nothing, until another organization opens.
  noteTeamUseSent(teamID: string): void;
  // The server didn't record the use of this team just sent: its next use is
  // sent again.
  forgetTeamUseSent(teamID: string): void;
  setLoaded(loaded: boolean): void;
  // Loads the organizations again after they failed to.
  retryLookup(): void;
  // Loads the open organization's teams again after they failed to.
  retryTeams(): void;
  // `orgID` is open: ignored if another organization is active by now.
  setOrgOpen(orgID: string): void;
  // The caller's own personal organization and its default team, as the server
  // gave them, in one update. Saves nothing: without organizations there is no
  // choice to remember.
  setPersonalScope(org: Org, team: Team): void;
  setStandIn(standIn: OrgTeamState["standIn"]): void;
  // Closes the open workspace and leaves the saved choice alone: requests go
  // out with no organization (the personal workspace) until the next opens.
  dropScope(): void;
  // The server refused the open team organization: the caller was removed
  // from it, or it was deleted. In one update, before any other request can
  // name it, it closes and the list drops it; the caller's own personal
  // organization opens and is saved in its place, or, until the server has
  // named that, requests go out with none. A refusal for an organization
  // already left, or for the personal one, changes nothing.
  loseOrg(orgID: string, isDeleted?: boolean): void;
  // They are no longer in the organization this browser had open last.
  noteLostOrg(lostOrg: LostOrg): void;
  // The person has been told which organization they lost.
  forgetLostOrg(): void;
  // The server refused the open team of the open organization: the caller
  // left it or was taken out of it, or it was archived. In one update,
  // before any other request can name it, the organization's home opens in
  // its place and the list drops it; the organization stays open. A refusal
  // for a team that isn't the open one changes nothing.
  loseTeam(orgID: string, teamID: string): void;
  // Records the caller's own personal organization, and opens it if a lost
  // organization left the app waiting for it.
  setPersonalOrgID(orgID: string): void;
  missPersonalOrg(): void;
  // The server couldn't name it: nothing waits for it until a retry.
  stopAwaitingPersonalOrg(): void;
  clearContext(): void;
}

// Whether it had loaded or not: a second switch before the first loaded still
// leaves state behind that belongs to the organization in between.
function countSwitch(state: OrgTeamState, orgID: string | null) {
  const replacesOrg = state.activeOrgID !== null && state.activeOrgID !== orgID;
  return replacesOrg
    ? {
        switchCount: state.switchCount + 1,
        orgLeftOn: window.location.pathname,
      }
    : {};
}

// What opening `orgID` as the workspace (null: none) sets, whichever way it
// opens: its team, if one is given, and its teams and load start over, a
// switch is counted when another organization gives way, and nothing waits
// for the personal organization any more.
function openScope(
  state: OrgTeamState,
  orgID: string | null,
  team: Team | null = null,
) {
  const teams = team ? [team] : [];
  return {
    activeOrgID: orgID,
    activeTeamID: team?.id ?? null,
    teams,
    listedTeamIDs: listTeams(null, teams),
    lastSentTeamUse: null,
    isLoaded: false,
    isOrgOpen: false,
    leavingPath: null,
    ...countSwitch(state, orgID),
    awaitingPersonalOrg: false,
    standIn: null,
  };
}

export const useOrgTeamStore = create<OrgTeamState>((set, get) => ({
  // Empty until the server confirms a workspace for this user, on the server
  // and in the browser alike. OrgTeamProvider reads the saved organization
  // only once the server has listed it.
  activeOrgID: null,
  activeTeamID: null,
  orgs: [],
  teams: [],
  listedTeamIDs: null,
  lastSentTeamUse: null,
  isLoaded: false,
  isOrgOpen: false,
  leavingPath: null,
  orgLeftOn: null,
  switchCount: 0,
  lookupRetries: 0,
  teamRetries: 0,
  personalOrgID: null,
  awaitingPersonalOrg: false,
  missesPersonalOrg: false,
  personalOrgFailed: false,
  standIn: null,
  lostOrg: null,

  setActiveOrg(orgID: string, leavingPath: string | null = null) {
    storage.set(Key.ACTIVE_ORG, orgID);
    keepLastOrganization(get().orgs.find((org) => org.id === orgID));
    set((state) => ({ ...openScope(state, orgID), leavingPath }));
    storage.clean(Key.ACTIVE_TEAM);
  },

  arriveAt(pathname: string | null) {
    const { leavingPath, orgLeftOn } = get();
    if (leavingPath !== null && leavingPath !== pathname) {
      set({ leavingPath: null });
    }
    if (orgLeftOn !== null && orgLeftOn !== pathname) {
      set({ orgLeftOn: null });
    }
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
    // The open one may have been opened before the list had its name.
    const open = orgs.find(({ id }) => id === get().activeOrgID);
    if (open && !open.isPersonal) keepLastOrganization(open);
  },

  setTeams(teams: Team[]) {
    set((state) => ({
      teams,
      listedTeamIDs: listTeams(state.listedTeamIDs, teams),
    }));
  },

  recordTeamUse(teamID: string, at: number) {
    set((state) => {
      const team = state.teams.find((member) => member.id === teamID);
      if (!team) return state;
      return {
        teams: state.teams.map((member) =>
          member.id === teamID ? { ...member, lastUsedAt: at } : member,
        ),
        listedTeamIDs:
          state.listedTeamIDs && listOpenedTeam(state.listedTeamIDs, team),
      };
    });
  },

  noteTeamUseSent(teamID: string) {
    set({ lastSentTeamUse: teamID });
  },

  forgetTeamUseSent(teamID: string) {
    set((state) =>
      state.lastSentTeamUse === teamID ? { lastSentTeamUse: null } : state,
    );
  },

  setLoaded(loaded: boolean) {
    set({ isLoaded: loaded });
  },

  retryLookup() {
    set((state) => ({
      lookupRetries: state.lookupRetries + 1,
      missesPersonalOrg: state.missesPersonalOrg || state.personalOrgFailed,
      personalOrgFailed: false,
      standIn: state.standIn && "waiting",
      isLoaded: state.activeOrgID !== null && state.isLoaded,
    }));
  },

  retryTeams() {
    set((state) => ({ teamRetries: state.teamRetries + 1 }));
  },

  setOrgOpen(orgID: string) {
    if (get().activeOrgID === orgID) set({ isOrgOpen: true });
  },

  setPersonalScope(org: Org, team: Team) {
    set((state) => ({
      ...openScope(state, org.id, team),
      orgs: [org],
      isLoaded: true,
      personalOrgID: org.id,
    }));
  },

  setStandIn(standIn: OrgTeamState["standIn"]) {
    set({ standIn });
  },

  dropScope() {
    set((state) => ({ ...openScope(state, null), orgs: [] }));
  },

  loseOrg(orgID: string, isDeleted = false) {
    const state = get();
    const lost = state.orgs.find((org) => org.id === orgID);
    if (state.activeOrgID !== orgID || !lost || lost.isPersonal) return;
    const personalID = state.personalOrgID;
    if (personalID) storage.set(Key.ACTIVE_ORG, personalID);
    else storage.clean(Key.ACTIVE_ORG);
    storage.clean(Key.ACTIVE_TEAM);
    forgetLastOrganization(orgID);
    set({
      ...openScope(state, personalID),
      orgs: state.orgs.filter((org) => org.id !== orgID),
      // Its teams load next. Until it is named, requests go out with no
      // organization, which the server answers from the caller's own, so
      // nothing waits.
      isLoaded: personalID === null,
      awaitingPersonalOrg: personalID === null,
      lostOrg: { name: lost.name, isDeleted, wasOpen: true },
    });
  },

  noteLostOrg(lostOrg: LostOrg) {
    set({ lostOrg });
  },

  forgetLostOrg() {
    set({ lostOrg: null });
  },

  loseTeam(orgID: string, teamID: string) {
    const state = get();
    if (state.activeOrgID !== orgID || state.activeTeamID !== teamID) return;
    storage.clean(Key.ACTIVE_TEAM);
    const teams = state.teams.filter((team) => team.id !== teamID);
    set({
      activeTeamID: null,
      teams,
      listedTeamIDs: listTeams(state.listedTeamIDs, teams),
    });
  },

  setPersonalOrgID(orgID: string) {
    const named = {
      personalOrgID: orgID,
      missesPersonalOrg: false,
      personalOrgFailed: false,
    };
    if (!get().awaitingPersonalOrg) {
      set(named);
      return;
    }
    storage.set(Key.ACTIVE_ORG, orgID);
    set((state) => ({ ...openScope(state, orgID), ...named }));
  },

  missPersonalOrg() {
    if (get().personalOrgID === null) {
      set({ missesPersonalOrg: true, personalOrgFailed: false });
    }
  },

  stopAwaitingPersonalOrg() {
    set({
      awaitingPersonalOrg: false,
      missesPersonalOrg: false,
      personalOrgFailed: true,
    });
  },

  // Signing out isn't a switch: switchCount stays, so the subtrees keyed on it
  // aren't rebuilt, and each provider under them drops a signed-out user's
  // state itself, as CredentialsProvider's logged-out branch does.
  clearContext() {
    storage.clean(Key.ACTIVE_ORG);
    storage.clean(Key.ACTIVE_TEAM);
    clearLastOrganization();
    set({
      activeOrgID: null,
      activeTeamID: null,
      orgs: [],
      teams: [],
      listedTeamIDs: null,
      lastSentTeamUse: null,
      isLoaded: false,
      isOrgOpen: false,
      leavingPath: null,
      orgLeftOn: null,
      personalOrgID: null,
      awaitingPersonalOrg: false,
      missesPersonalOrg: false,
      personalOrgFailed: false,
      standIn: null,
      lostOrg: null,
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

interface OpenWorkspace {
  activeTeamID: string | null;
  isLoaded: boolean;
  isOrgOpen: boolean;
  leavingPath: string | null;
}

/**
 * Whether requests for the active organization may go out: as soon as it is
 * open, without waiting for its teams. It opens at its home, with no team
 * active: the saved team is never read back. One made active before the teams
 * load waits for them, in case the person isn't in it. What lists or picks
 * teams waits for `isLoaded`. On a switch it waits for Home too, or for the
 * teams if Home takes longer: the page being left has no use for the answers.
 */
export function isWorkspaceOpen(state: OpenWorkspace): boolean {
  if (state.isLoaded) return true;
  return (
    state.isOrgOpen && state.activeTeamID === null && state.leavingPath === null
  );
}
