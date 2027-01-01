import { useCopilotUIStore } from "@/app/(platform)/copilot/store";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { useRouter } from "next/navigation";
import {
  areOrganizationsOff,
  emptyScopedQueries,
  refreshFlags,
} from "./scoped-queries";
import { insistOnHome } from "./insist-on-home";
import { startPendingOpen } from "./pending-open";
import { useOrgTeamStore } from "./store";
import { whenOrganizationOpens } from "./when-organization-opens";

export const HOME_PATH = "/home";

export function useOrganizationNavigation() {
  const router = useRouter();

  /**
   * Switches to the organization and opens Home, or `path`, a page of that
   * organization's. Answers whether it is open: not when the person went
   * elsewhere first, or when it closed again.
   */
  async function openOrganization(organizationId: string, path = HOME_PATH) {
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
      // A page is told from another by its path: a tab of the same one isn't left.
      const isLeaving = pathname !== path.split("?")[0];
      setActiveOrg(organizationId, isLeaving ? pathname : null);
      emptyScopedQueries();
    }
    router.replace(path);
    insistOnHome({
      isWanted: isStillWanted,
      goHome: () => router.replace(path),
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
  const isLatest = startPendingOpen();
  const userID = useAuthStore.getState().user?.id;
  return () => isLatest() && useAuthStore.getState().user?.id === userID;
}
