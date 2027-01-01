import { getGetExpertQueryKey } from "@/app/api/__generated__/endpoints/experts/experts";
import type { Expert } from "@/app/api/__generated__/models/expert";
import { invalidateExpertRosterQueries } from "@/services/experts/invalidate-experts";
import { useUpdateExpertSoul } from "@/services/experts/scoped-mutations";
import { useQueryClient } from "@tanstack/react-query";
import type { KeptSoul } from "./useKeptSoul";
import { useSoulForm } from "./useSoulForm";

interface Args {
  expert: Expert;
  keptSoul?: KeptSoul;
  onClose: () => void;
}

export function useSoulDrawer({ expert, keptSoul, onClose }: Args) {
  const queryClient = useQueryClient();
  const { mutateAsync: updateSoul, isPending } = useUpdateExpertSoul();
  const form = useSoulForm({
    expert,
    keptSoul,
    onClose,
    send: async (soul) => {
      await updateSoul({ expertId: expert.id, data: soul });
      await Promise.all([
        invalidateExpertRosterQueries(queryClient),
        queryClient.invalidateQueries({
          queryKey: getGetExpertQueryKey(expert.id),
        }),
      ]);
    },
  });
  return { ...form, isPending };
}
