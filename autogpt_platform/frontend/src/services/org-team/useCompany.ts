import { useOrgTeamStore } from "./store";

/** The company that is open, or null when a person works on their own. */
export function useCompany() {
  return useOrgTeamStore(
    (state) =>
      state.orgs.find(
        (org) => org.id === state.activeOrgID && !org.isPersonal,
      ) ?? null,
  );
}
