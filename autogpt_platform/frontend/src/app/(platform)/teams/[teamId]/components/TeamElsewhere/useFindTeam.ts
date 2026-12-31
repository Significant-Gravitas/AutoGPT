import { useQueries } from "@tanstack/react-query";

import { getGetV2GetWorkspaceDetailsQueryOptions } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { okData } from "@/app/api/helpers";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { useOrganizationPlaces } from "@/components/layout/Navbar/components/OrganizationSwitcher/useOrganizationPlaces";

import { isTeamNotThere } from "../../helpers";

/** The team, looked for in every organization the person is in: its address
 *  doesn't say whose it is. */
export function useFindTeam(teamID: string) {
  const { organizations } = useOrganizationPlaces();
  const answers = useQueries({
    queries: organizations.map(({ id }) =>
      getGetV2GetWorkspaceDetailsQueryOptions(id, teamID, {
        request: getTenantRequestInit(id, null),
        query: {
          select: okData,
          // An organization without it answers the same every time.
          retry: (failures, error) => !isTeamNotThere(error) && failures < 1,
        },
      }),
    ),
  });
  const index = answers.findIndex(({ data }) => data);
  const team = answers[index]?.data;

  const failed = answers.filter(
    ({ isError, error }) => isError && !isTeamNotThere(error),
  );
  const isAskingAgain = failed.some(({ isFetching }) => isFetching);

  return {
    found: team ? { team, org: organizations[index] } : null,
    isLooking:
      !team && (isAskingAgain || answers.some(({ isLoading }) => isLoading)),
    // The team may be in one that couldn't answer.
    hasFailed: !team && failed.length > 0,
    retry: () => failed.forEach(({ refetch }) => void refetch()),
  };
}
