import {
  useGetTeamExpert,
  useUpdateTeamExpertProfile,
} from "@/app/api/__generated__/endpoints/experts/experts";
import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import { okData } from "@/app/api/helpers";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { invalidateTeamExpert } from "@/services/experts/invalidate-team-experts";
import { useQueryClient } from "@tanstack/react-query";
import { newestOf } from "./helpers";
import { useSoulForm } from "./useSoulForm";

interface Args {
  expert: TeamExpert;
  onClose: () => void;
}

export function useTeamSoul({ expert, onClose }: Args) {
  const queryClient = useQueryClient();
  const request = getTenantRequestInit(expert.organization_id, null);
  const { mutateAsync, isPending } = useUpdateTeamExpertProfile({ request });
  // Another manager may have saved it since the page read it.
  const atOpening = useGetTeamExpert(
    expert.organization_id,
    expert.team_id,
    expert.id,
    { query: { select: okData, refetchOnMount: "always" }, request },
  );
  const form = useSoulForm({
    expert: newestOf(atOpening, atOpening.data?.expert) ?? expert,
    onClose,
    send: (soul) =>
      mutateAsync({
        orgId: expert.organization_id,
        wsId: expert.team_id,
        expertId: expert.id,
        data: soul,
      }),
    readAgain: () => invalidateTeamExpert(queryClient, expert),
  });
  return { ...form, isPending };
}
