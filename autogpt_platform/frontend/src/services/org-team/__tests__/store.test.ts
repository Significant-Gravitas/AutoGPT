import type { Org } from "@/services/org-team/store";
import { Key, storage } from "@/services/storage/local-storage";
import { beforeEach, describe, expect, it, onTestFinished, vi } from "vitest";

import { useOrgTeamStore } from "../store";

function seedStore() {
  useOrgTeamStore.setState({
    lostOrg: null,
    activeOrgID: null,
    activeTeamID: null,
    orgs: [],
    teams: [],
    isLoaded: false,
    orgLeftOn: null,
    switchCount: 0,
    personalOrgID: null,
    awaitingPersonalOrg: false,
  });
}

const ORG: Org = {
  id: "org-1",
  name: "Acme",
  slug: "acme",
  avatarUrl: null,
  isPersonal: false,
  memberCount: 3,
};

const TEAM = {
  id: "team-1",
  name: "Engineering",
  slug: "engineering",
  isDefault: true,
  joinPolicy: "OPEN",
  orgId: "org-1",
};

describe("useOrgTeamStore", () => {
  beforeEach(() => {
    window.localStorage.clear();
    seedStore();
  });

  it("setActiveOrg persists the org and clears active and cached teams", () => {
    useOrgTeamStore.getState().setActiveTeam("team-stale");
    useOrgTeamStore.getState().setTeams([TEAM]);

    useOrgTeamStore.getState().setActiveOrg("org-1");

    const state = useOrgTeamStore.getState();
    expect(state.activeOrgID).toBe("org-1");
    expect(state.activeTeamID).toBeNull();
    expect(state.teams).toEqual([]);
    expect(state.isLoaded).toBe(false);
    expect(storage.get(Key.ACTIVE_ORG)).toBe("org-1");
    expect(storage.get(Key.ACTIVE_TEAM)).toBeNull();
  });

  it("setActiveTeam persists the team id", () => {
    useOrgTeamStore.getState().setActiveTeam("team-1");

    expect(useOrgTeamStore.getState().activeTeamID).toBe("team-1");
    expect(storage.get(Key.ACTIVE_TEAM)).toBe("team-1");
  });

  it("setActiveTeam(null) clears the persisted team", () => {
    useOrgTeamStore.getState().setActiveTeam("team-1");

    useOrgTeamStore.getState().setActiveTeam(null);

    expect(useOrgTeamStore.getState().activeTeamID).toBeNull();
    expect(storage.get(Key.ACTIVE_TEAM)).toBeNull();
  });

  it("setOrgs and setTeams replace the lists", () => {
    useOrgTeamStore.getState().setOrgs([ORG]);
    useOrgTeamStore.getState().setTeams([TEAM]);

    expect(useOrgTeamStore.getState().orgs).toEqual([ORG]);
    expect(useOrgTeamStore.getState().teams).toEqual([TEAM]);
  });

  it("clearContext wipes state and persisted org/team (logout path)", () => {
    useOrgTeamStore.getState().setOrgs([ORG]);
    useOrgTeamStore.getState().setActiveOrg(ORG.id);
    useOrgTeamStore.getState().setActiveTeam("team-1");
    useOrgTeamStore.getState().setTeams([TEAM]);
    useOrgTeamStore.getState().setLoaded(true);
    useOrgTeamStore.getState().setPersonalOrgID("personal-1");
    expect(storage.get(Key.LAST_ORGANIZATION)).not.toBeNull();

    useOrgTeamStore.getState().clearContext();

    const state = useOrgTeamStore.getState();
    expect(state.activeOrgID).toBeNull();
    expect(state.activeTeamID).toBeNull();
    expect(state.orgs).toEqual([]);
    expect(state.teams).toEqual([]);
    expect(state.isLoaded).toBe(false);
    // The next user's is asked for afresh.
    expect(state.personalOrgID).toBeNull();
    expect(storage.get(Key.ACTIVE_ORG)).toBeNull();
    expect(storage.get(Key.ACTIVE_TEAM)).toBeNull();
    expect(storage.get(Key.LAST_ORGANIZATION)).toBeNull();
  });

  it("starts empty even with an organization saved, and leaves the saved one alone", async () => {
    storage.set(Key.ACTIVE_ORG, "org-saved");
    storage.set(Key.ACTIVE_TEAM, "team-saved");
    vi.resetModules();

    const { useOrgTeamStore: freshStore } = await import("../store");

    expect(freshStore.getState()).toMatchObject({
      activeOrgID: null,
      activeTeamID: null,
      isLoaded: false,
      switchCount: 0,
    });
    expect(storage.get(Key.ACTIVE_ORG)).toBe("org-saved");
    expect(storage.get(Key.ACTIVE_TEAM)).toBe("team-saved");
  });

  it("setPersonalScope opens the personal organization and its default team in one update, saving nothing", () => {
    const updates = vi.fn();
    const unsubscribe = useOrgTeamStore.subscribe(updates);

    useOrgTeamStore.getState().setPersonalScope(ORG, TEAM);
    unsubscribe();

    expect(updates).toHaveBeenCalledTimes(1);
    expect(useOrgTeamStore.getState()).toMatchObject({
      activeOrgID: "org-1",
      activeTeamID: "team-1",
      orgs: [ORG],
      teams: [TEAM],
      isLoaded: true,
    });
    expect(storage.get(Key.ACTIVE_ORG)).toBeNull();
    expect(storage.get(Key.ACTIVE_TEAM)).toBeNull();
  });

  describe("switchCount", () => {
    it("stays put as the first workspace opens", () => {
      useOrgTeamStore.getState().setActiveOrg("org-1");
      useOrgTeamStore.getState().setLoaded(true);
      expect(useOrgTeamStore.getState().switchCount).toBe(0);

      seedStore();
      useOrgTeamStore.getState().setPersonalScope(ORG, TEAM);
      expect(useOrgTeamStore.getState().switchCount).toBe(0);
    });

    it("goes up each time an organization gives way to another, loaded or not", () => {
      useOrgTeamStore.getState().setPersonalScope(ORG, TEAM);

      useOrgTeamStore.getState().setActiveOrg("org-2");
      expect(useOrgTeamStore.getState().switchCount).toBe(1);

      // Replaced again before it loaded: what was rebuilt for org-2 holds
      // org-2's state, so it is rebuilt again.
      useOrgTeamStore.getState().setActiveOrg("org-3");
      expect(useOrgTeamStore.getState().switchCount).toBe(2);

      useOrgTeamStore.getState().setPersonalScope(ORG, TEAM);
      expect(useOrgTeamStore.getState().switchCount).toBe(3);
    });

    it("goes up when dropScope closes a workspace, which keeps the saved choice", () => {
      useOrgTeamStore.getState().setActiveOrg("org-1");

      useOrgTeamStore.getState().dropScope();

      expect(useOrgTeamStore.getState()).toMatchObject({
        activeOrgID: null,
        activeTeamID: null,
        isLoaded: false,
        switchCount: 1,
      });
      expect(storage.get(Key.ACTIVE_ORG)).toBe("org-1");

      // Nothing open to close: not a switch.
      useOrgTeamStore.getState().dropScope();
      expect(useOrgTeamStore.getState().switchCount).toBe(1);
    });

    it("stays put when the loaded organization is chosen again, or only its team changes", () => {
      useOrgTeamStore.getState().setPersonalScope(ORG, TEAM);

      useOrgTeamStore.getState().setPersonalScope(ORG, TEAM);
      useOrgTeamStore.getState().setActiveTeam("team-2");
      useOrgTeamStore.getState().setActiveOrg("org-1");

      expect(useOrgTeamStore.getState().switchCount).toBe(0);
    });
  });

  it("remembers the page an organization was left on, until another page opens", () => {
    window.history.replaceState(null, "", "/settings/organization");
    onTestFinished(() => window.history.replaceState(null, "", "/"));
    const { arriveAt, setActiveOrg } = useOrgTeamStore.getState();
    setActiveOrg("org-1");
    expect(useOrgTeamStore.getState().orgLeftOn).toBeNull();

    setActiveOrg("org-2");
    arriveAt("/settings/organization");
    expect(useOrgTeamStore.getState().orgLeftOn).toBe("/settings/organization");

    arriveAt("/home");
    expect(useOrgTeamStore.getState().orgLeftOn).toBeNull();
  });

  it("keeps the name of a company's organization while it is open, and never the person's own", () => {
    const personal = { ...ORG, id: "personal-1", isPersonal: true };
    useOrgTeamStore.getState().setOrgs([personal, ORG]);
    useOrgTeamStore.getState().setActiveOrg(personal.id);
    expect(storage.get(Key.LAST_ORGANIZATION)).toBeNull();

    useOrgTeamStore.getState().setActiveOrg(ORG.id);
    expect(JSON.parse(storage.get(Key.LAST_ORGANIZATION) ?? "")).toEqual({
      id: ORG.id,
      name: ORG.name,
    });

    useOrgTeamStore.getState().setActiveOrg(personal.id);
    expect(storage.get(Key.LAST_ORGANIZATION)).toBeNull();
  });

  describe("loseOrg", () => {
    const PERSONAL: Org = {
      ...ORG,
      id: "personal-1",
      name: "Personal",
      slug: "personal",
      isPersonal: true,
      memberCount: 1,
    };
    // Another person's personal organization, which a member's list can
    // hold too, ahead of their own.
    const THEIRS: Org = { ...PERSONAL, id: "personal-of-someone-else" };

    function openTeamOrg(orgs: Org[]) {
      useOrgTeamStore.getState().setOrgs(orgs);
      useOrgTeamStore.getState().setActiveOrg(ORG.id);
      useOrgTeamStore.getState().setActiveTeam(TEAM.id);
      useOrgTeamStore.getState().setTeams([TEAM]);
      useOrgTeamStore.getState().setLoaded(true);
    }

    it("opens and saves the caller's own personal organization, as the server named it, in one update, and drops the lost one from the list", () => {
      useOrgTeamStore.getState().setPersonalOrgID(PERSONAL.id);
      openTeamOrg([THEIRS, PERSONAL, ORG]);
      expect(storage.get(Key.LAST_ORGANIZATION)).not.toBeNull();
      const updates = vi.fn();
      const unsubscribe = useOrgTeamStore.subscribe(updates);

      useOrgTeamStore.getState().loseOrg(ORG.id);
      unsubscribe();

      expect(updates).toHaveBeenCalledTimes(1);
      expect(useOrgTeamStore.getState()).toMatchObject({
        activeOrgID: PERSONAL.id,
        activeTeamID: null,
        orgs: [THEIRS, PERSONAL],
        teams: [],
        isLoaded: false,
        switchCount: 1,
        awaitingPersonalOrg: false,
        lostOrg: { name: ORG.name, isDeleted: false, wasOpen: true },
      });
      expect(storage.get(Key.ACTIVE_ORG)).toBe(PERSONAL.id);
      expect(storage.get(Key.ACTIVE_TEAM)).toBeNull();
      expect(storage.get(Key.LAST_ORGANIZATION)).toBeNull();
    });

    it("changes nothing for an organization already left, or for the personal one", () => {
      useOrgTeamStore.getState().setPersonalOrgID(PERSONAL.id);
      openTeamOrg([PERSONAL, ORG]);
      const updates = vi.fn();
      const unsubscribe = useOrgTeamStore.subscribe(updates);

      useOrgTeamStore.getState().loseOrg("org-left-earlier");
      unsubscribe();
      expect(updates).not.toHaveBeenCalled();
      expect(useOrgTeamStore.getState().lostOrg).toBeNull();

      useOrgTeamStore.getState().loseOrg(ORG.id);
      useOrgTeamStore.getState().forgetLostOrg();
      const afterLoss = useOrgTeamStore.getState();
      useOrgTeamStore.getState().loseOrg(ORG.id);
      useOrgTeamStore.getState().loseOrg(PERSONAL.id);
      expect(useOrgTeamStore.getState()).toBe(afterLoss);
      expect(afterLoss.lostOrg).toBeNull();
      expect(storage.get(Key.ACTIVE_ORG)).toBe(PERSONAL.id);
    });

    it("before the server has named the personal organization, closes the lost one with none open, then opens the personal one once it is named", () => {
      openTeamOrg([THEIRS, PERSONAL, ORG]);

      useOrgTeamStore.getState().loseOrg(ORG.id);

      // Requests go out with no organization, which the server answers from
      // the caller's own: nothing is guessed from the list.
      expect(useOrgTeamStore.getState()).toMatchObject({
        activeOrgID: null,
        activeTeamID: null,
        orgs: [THEIRS, PERSONAL],
        isLoaded: true,
        awaitingPersonalOrg: true,
        switchCount: 1,
      });
      expect(storage.get(Key.ACTIVE_ORG)).toBeNull();

      useOrgTeamStore.getState().setPersonalOrgID(PERSONAL.id);

      expect(useOrgTeamStore.getState()).toMatchObject({
        personalOrgID: PERSONAL.id,
        activeOrgID: PERSONAL.id,
        isLoaded: false,
        awaitingPersonalOrg: false,
        switchCount: 1,
      });
      expect(storage.get(Key.ACTIVE_ORG)).toBe(PERSONAL.id);
    });

    it("keeps an organization opened meanwhile when the personal one is named later", () => {
      openTeamOrg([PERSONAL, ORG, { ...ORG, id: "org-2" }]);
      useOrgTeamStore.getState().loseOrg(ORG.id);
      useOrgTeamStore.getState().setActiveOrg("org-2");

      useOrgTeamStore.getState().setPersonalOrgID(PERSONAL.id);

      expect(useOrgTeamStore.getState()).toMatchObject({
        personalOrgID: PERSONAL.id,
        activeOrgID: "org-2",
        awaitingPersonalOrg: false,
      });
    });
  });
});
