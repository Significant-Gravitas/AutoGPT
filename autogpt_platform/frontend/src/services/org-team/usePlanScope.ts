import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { useOrgTeamStore } from "./store";

// Whose plan counts, in the active organization or `organizationOverride`,
// such as the one a chat belongs to: the person's own, or their team
// organization's. Pending until sign-in and the organizations load, so a personal plan
// doesn't flash inside a team.
export function usePlanScope(organizationOverride?: string | null) {
  const isLoggedIn = useAuthStore((state) => Boolean(state.user));
  const isUserLoading = useAuthStore((state) => state.isUserLoading);
  return useOrgTeamStore((state) => {
    const active = state.orgs.find(
      (org) => org.id === (organizationOverride ?? state.activeOrgID),
    );
    if (active) return active.isPersonal ? "personal" : "team";
    if (isUserLoading) return "pending";
    if (!isLoggedIn) return "personal";
    // Everyone signed in works in some organization, so none open once the
    // load ends means it failed, not that the plan is their own.
    return state.isLoaded && !state.awaitingPersonalOrg ? "unknown" : "pending";
  });
}
