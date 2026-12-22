import { useAuth } from "@/lib/auth/hooks/useAuth";
import { useOrgTeamStore } from "./store";

// Whose plan a billing screen shows: the person's own, or their team
// organization's. Pending until the organizations load, so a personal plan
// doesn't flash inside a team.
export function usePlanScope() {
  const { isLoggedIn } = useAuth();
  return useOrgTeamStore((state) => {
    const active = state.orgs.find((org) => org.id === state.activeOrgID);
    if (active) return active.isPersonal ? "personal" : "team";
    return isLoggedIn && !state.isLoaded ? "pending" : "personal";
  });
}
