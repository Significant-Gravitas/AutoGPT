import { getV2ListOrganizationMembers } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { okData } from "@/app/api/helpers";
import { Button } from "@/components/atoms/Button/Button";
import {
  getLastUsedTeam,
  getTenantRequestInit,
} from "@/components/contextual/TeamPicker/helpers";
import { toast } from "@/components/molecules/Toast/use-toast";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { type Org, useOrgTeamStore } from "@/services/org-team/store";
import { useOrganizationNavigation } from "@/services/org-team/useOrganizationNavigation";
import { useRouter } from "next/navigation";
import { whenTeamsLoad } from "@/services/org-team/when-organization-opens";
import { useExpertsLabels } from "@/services/experts/experts-label";
import { getPageName } from "@/app/(platform)/PlatformChrome/components/PlaceChip/helpers";
import { roleOf } from "./helpers";

/** Switches to a place from a list of them: its Home opens, and a message says
 *  where the person is and offers the page they left. */
export function useSwitchPlace() {
  const router = useRouter();
  const { openOrganization } = useOrganizationNavigation();
  const expertsLabels = useExpertsLabels();

  // `page`: the one they left, by its name, if this place has it too.
  function say(
    path: string,
    page: string | null,
    title: string,
    description: string,
  ) {
    const message = toast({
      title,
      description,
      replaceKey: "place",
      action: page ? (
        <Button
          variant="secondary"
          size="xs"
          shape="sharp"
          onClick={() => {
            message.dismiss();
            router.push(path);
          }}
        >
          Open {page}
        </Button>
      ) : undefined,
    });
  }

  async function switchToOrganization(org: Org) {
    const { id, name } = org;
    const { pathname } = window.location;
    if (!(await openOrganization(id))) return;
    const isStillThere = watchPlace(id);
    const [role] = await Promise.all([readRole(id), whenTeamsLoad(id)]);
    // They have switched again, or lost it: a newer message says so.
    if (!isStillThere()) return;
    const destination = readDestination(org);
    say(
      pathname,
      getPageName(pathname, expertsLabels.name, false),
      `You're in ${name} now`,
      [
        role && `You're ${role} here.`,
        destination && `New work belongs to ${destination}.`,
      ]
        .filter(Boolean)
        .join(" "),
    );
  }

  async function switchToOwnPlace({ id }: Org) {
    const { pathname } = window.location;
    if (!(await openOrganization(id))) return;
    say(
      pathname,
      getPageName(pathname, expertsLabels.name, true),
      "You're in your personal account now",
      "Only you see work here.",
    );
  }

  return { switchToOrganization, switchToOwnPlace };
}

// Answers whether the organization is still the one opened now: not once
// another has taken its place, even if the person has come back since.
function watchPlace(orgID: string) {
  const { switchCount } = useOrgTeamStore.getState();
  return () => {
    const state = useOrgTeamStore.getState();
    return state.activeOrgID === orgID && state.switchCount === switchCount;
  };
}

// Where new work goes there: the team last picked, if the person is still in
// it, else the organization. Null while its teams are missing, as nothing is
// saved until they have loaded.
function readDestination({ id, name, isPersonal }: Org) {
  const { isLoaded, teams } = useOrgTeamStore.getState();
  if (!isLoaded || (!isPersonal && teams.length === 0)) return null;
  const teamID = getLastUsedTeam(id);
  return teams.find((team) => team.id === teamID)?.name ?? name;
}

async function readRole(orgID: string) {
  const userID = useAuthStore.getState().user?.id;
  try {
    const members = okData(
      await getV2ListOrganizationMembers(
        orgID,
        getTenantRequestInit(orgID, null),
      ),
    );
    const member = members?.find(({ user_id }) => user_id === userID);
    return member ? roleOf(member) : null;
  } catch {
    return null;
  }
}
