import { useCopilotUIStore } from "@/app/(platform)/copilot/store";
import { useRouter } from "next/navigation";
import {
  areOrganizationsOff,
  refreshFlags,
  resetScopedQueries,
} from "./scoped-queries";
import { useOrgTeamStore } from "./store";

export function useOrganizationNavigation() {
  const router = useRouter();

  async function openOrganization(organizationId: string) {
    // Joining an organization is what turns organizations on for many people:
    // on the answer from before they joined, it would close again at once.
    if (areOrganizationsOff()) await refreshFlags();
    else void refreshFlags();
    const chat = useCopilotUIStore.getState();
    chat.setInitialPrompt(null);
    chat.resetArtifactPanel();
    useCopilotUIStore.setState({ copilotLlmAuth: null });
    useOrgTeamStore.getState().setActiveOrg(organizationId);
    resetScopedQueries();
    router.replace("/home");
  }

  return { openOrganization };
}
