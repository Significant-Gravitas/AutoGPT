import {
  getGetTeamExpertQueryKey,
  getListTeamExpertsQueryKey,
  useGetTeamExpert,
  useUpdateTeamExpertProfile,
} from "@/app/api/__generated__/endpoints/experts/experts";
import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import { okData } from "@/app/api/helpers";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { invalidateTeamExpert } from "@/services/experts/invalidate-team-experts";
import { useQueryClient } from "@tanstack/react-query";
import { useSoulForm } from "./useSoulForm";

interface Args {
  expert: TeamExpert;
  onClose: () => void;
}

export function useTeamSoul({ expert, onClose }: Args) {
  const queryClient = useQueryClient();
  const request = getTenantRequestInit(expert.organization_id, null);
  const { mutateAsync, isPending } = useUpdateTeamExpertProfile({ request });
  const atOpening = useGetTeamExpert(
    expert.organization_id,
    expert.team_id,
    expert.id,
    { query: { select: okData, refetchOnMount: "always" }, request },
  );
  const form = useSoulForm({
    expert,
    read: { expert: atOpening.data?.expert, at: atOpening.dataUpdatedAt },
    onClose,
    send: async (soul) => {
      const response = await mutateAsync({
        orgId: expert.organization_id,
        wsId: expert.team_id,
        expertId: expert.id,
        data: soul,
      });
      if (response.status !== 200) throw new Error("The Soul wasn't saved");
      return response.data.expert;
    },
    dropReads: () =>
      Promise.all(
        [
          getListTeamExpertsQueryKey(expert.organization_id, expert.team_id),
          getGetTeamExpertQueryKey(
            expert.organization_id,
            expert.team_id,
            expert.id,
          ),
        ].map((queryKey) => queryClient.cancelQueries({ queryKey })),
      ),
    readAgain: () => invalidateTeamExpert(queryClient, expert),
  });
  return { ...form, isPending };
}
