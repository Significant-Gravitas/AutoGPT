import { isWorkspaceOpen, useOrgTeamStore } from "./store";

const OPEN_MAX_WAIT_MS = 10_000;
const TEAMS_MAX_WAIT_MS = 10_000;

/**
 * Whether the active organization, `orgID`, opens: false as soon as another
 * takes its place, or if it takes longer than OPEN_MAX_WAIT_MS.
 */
export function whenOrganizationOpens(orgID: string) {
  return new Promise<boolean>((resolve) => {
    function settle(isOpen: boolean) {
      clearTimeout(timer);
      unsubscribe();
      resolve(isOpen);
    }
    function check() {
      const state = useOrgTeamStore.getState();
      if (state.activeOrgID !== orgID) settle(false);
      else if (isWorkspaceOpen(state)) settle(true);
    }
    const timer = setTimeout(() => settle(false), OPEN_MAX_WAIT_MS);
    const unsubscribe = useOrgTeamStore.subscribe(check);
    check();
  });
}

/**
 * Settles once the active organization's teams, `orgID`'s, have loaded or
 * failed to, another takes its place, or TEAMS_MAX_WAIT_MS has passed.
 */
export function whenTeamsLoad(orgID: string) {
  return new Promise<void>((resolve) => {
    function settle() {
      clearTimeout(timer);
      unsubscribe();
      resolve();
    }
    function check() {
      const { activeOrgID, isLoaded } = useOrgTeamStore.getState();
      if (activeOrgID !== orgID || isLoaded) settle();
    }
    const timer = setTimeout(settle, TEAMS_MAX_WAIT_MS);
    const unsubscribe = useOrgTeamStore.subscribe(check);
    check();
  });
}
