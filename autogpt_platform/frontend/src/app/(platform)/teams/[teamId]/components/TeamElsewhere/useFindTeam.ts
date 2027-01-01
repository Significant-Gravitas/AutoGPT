import { useQueries } from "@tanstack/react-query";

import { getGetV2ListWorkspacesQueryOptions } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { okData } from "@/app/api/helpers";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { useOrganizationPlaces } from "@/components/layout/Navbar/components/OrganizationSwitcher/useOrganizationPlaces";

import { isTeamNotThere } from "../../helpers";

/** The team, looked for in the person's other organizations: its address
 *  doesn't say whose it is. Only among the teams each of them lists for this
 *  person, so that a private one is named only to somebody who may see it. */
export function useFindTeam(teamID: string) {
  const { organizations, active } = useOrganizationPlaces();
  const others = organizations.filter(
    (org) => !org.isPersonal && org.id !== active?.id,
  );
  const answers = useQueries({
    queries: others.map(({ id }) =>
      getGetV2ListWorkspacesQueryOptions(id, undefined, {
        request: getTenantRequestInit(id, null),
        query: {
          select: okData,
          // They may have been added to the team since the list was read.
          staleTime: 0,
          // One they are no longer in answers the same every time.
          retry: (failures, error) => !isTeamNotThere(error) && failures < 1,
        },
      }),
    ),
  });
  const teams = answers.map(({ data }) =>
    data?.find(({ id }) => id === teamID),
  );
  const index = teams.findIndex(Boolean);
  const team = teams[index];

  const failed = answers.filter(
    ({ isError, error }) => isError && !isTeamNotThere(error),
  );
  const isAskingAgain = failed.some(({ isFetching }) => isFetching);

  return {
    found: team ? { team, org: others[index] } : null,
    isLooking:
      !team &&
      (isAskingAgain ||
        answers.some(({ isFetchedAfterMount }) => !isFetchedAfterMount)),
    // The team may be in one that couldn't answer.
    hasFailed: !team && failed.length > 0,
    retry: () => failed.forEach(({ refetch }) => void refetch()),
  };
}
