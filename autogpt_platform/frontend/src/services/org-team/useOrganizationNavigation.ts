import { useCopilotUIStore } from "@/app/(platform)/copilot/store";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { useRouter } from "next/navigation";
import {
  areOrganizationsOff,
  refreshFlags,
  resetScopedQueries,
} from "./scoped-queries";
import { useOrgTeamStore } from "./store";
import { whenOrganizationOpens } from "./when-organization-opens";

// The last open anyone asked for, from whichever screen: an earlier one still
// waiting gives way to it.
let latestOpen: symbol | null = null;

export function useOrganizationNavigation() {
  const router = useRouter();

  /**
   * Switches to the organization and opens Home. Answers whether it is open:
   * not when the person went elsewhere first, or when it closed again.
   */
  async function openOrganization(organizationId: string) {
    const isStillWanted = startOpen();
    const refreshed = refreshFlags();
    // Joining an organization is what turns organizations on for many people:
    // on the answer from before they joined, it would close again at once.
    if (areOrganizationsOff()) {
      await refreshed;
      if (!isStillWanted()) return false;
    }
    const chat = useCopilotUIStore.getState();
    chat.setInitialPrompt(null);
    chat.resetArtifactPanel();
    useCopilotUIStore.setState({ copilotLlmAuth: null });
    useOrgTeamStore.getState().setActiveOrg(organizationId);
    resetScopedQueries();
    router.replace("/home");

    await refreshed;
    if (areOrganizationsOff()) return false;
    return whenOrganizationOpens(organizationId);
  }

  return { openOrganization };
}

// Answers whether this open is still what the person wants: they have asked
// for no other, are on the same page and are still signed in.
function startOpen() {
  const open = Symbol();
  latestOpen = open;
  const { pathname } = window.location;
  const userID = useAuthStore.getState().user?.id;
  return () =>
    latestOpen === open &&
    window.location.pathname === pathname &&
    useAuthStore.getState().user?.id === userID;
}
