import { useUpdateTeamExpertProfile } from "@/app/api/__generated__/endpoints/experts/experts";
import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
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
  const { mutateAsync, isPending } = useUpdateTeamExpertProfile({
    request: getTenantRequestInit(expert.organization_id, null),
  });
  const form = useSoulForm({
    expert,
    onClose,
    send: async (soul) => {
      await mutateAsync({
        orgId: expert.organization_id,
        wsId: expert.team_id,
        expertId: expert.id,
        data: soul,
      });
      await invalidateTeamExpert(queryClient, expert);
    },
  });
  return { ...form, isPending };
}
