import { useCopilotUIStore } from "@/app/(platform)/copilot/store";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { useRouter } from "next/navigation";
import {
  areOrganizationsOff,
  emptyScopedQueries,
  refreshFlags,
} from "./scoped-queries";
import { insistOnHome } from "./insist-on-home";
import { useOrgTeamStore } from "./store";
import { whenOrganizationOpens } from "./when-organization-opens";

// The last open anyone asked for, from whichever screen: an earlier one still
// waiting gives way to it.
let latestOpen: symbol | null = null;

export const HOME_PATH = "/home";

/** The person went to another page: an open still waiting is dropped. */
export function dropPendingOpen() {
  latestOpen = null;
}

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
    const { activeOrgID, setActiveOrg } = useOrgTeamStore.getState();
    if (activeOrgID !== organizationId) {
      const { pathname } = window.location;
      setActiveOrg(organizationId, pathname === HOME_PATH ? null : pathname);
      emptyScopedQueries();
    }
    router.replace(HOME_PATH);
    insistOnHome({
      isWanted: isStillWanted,
      goHome: () => router.replace(HOME_PATH),
    });

    await refreshed;
    if (areOrganizationsOff()) return false;
    return whenOrganizationOpens(organizationId);
  }

  return { openOrganization };
}

// Answers whether this open is still what the person wants: they have asked
// for no other, haven't left the page (`dropPendingOpen`) and are still
// signed in.
function startOpen() {
  const open = Symbol();
  latestOpen = open;
  const userID = useAuthStore.getState().user?.id;
  return () =>
    latestOpen === open && useAuthStore.getState().user?.id === userID;
}
