import { useAuth } from "@/lib/auth/hooks/useAuth";
import {
  selectIsSessionUnknown,
  useAuthStore,
} from "@/lib/auth/hooks/useAuthStore";
import { Flag, useFlagStatus } from "@/services/feature-flags/use-get-flag";

/**
 * Whether organizations are on for the account, for a page that exists only
 * with them. "failed" while nobody can say: not knowing is not off. Somebody
 * who has just signed out is on the way to the sign-in page, so that failed
 * nothing and still loads.
 */
export function useOrganizationsAnswer() {
  const { enabled, ready, answered } = useFlagStatus(Flag.SHOW_ORG_SETTINGS);
  const { isLoggedIn } = useAuth();
  const isSessionUnknown = useAuthStore(selectIsSessionUnknown);

  if (!ready || (!isLoggedIn && !isSessionUnknown)) return "loading";
  if (enabled) return "on";
  return answered ? "off" : "failed";
}
