import {
  getGetExpertQueryKey,
  getListExpertsQueryKey,
} from "@/app/api/__generated__/endpoints/experts/experts";
import type { Expert } from "@/app/api/__generated__/models/expert";
import { okData } from "@/app/api/helpers";
import { invalidateExpertRosterQueries } from "@/services/experts/invalidate-experts";
import { useUpdateExpertSoul } from "@/services/experts/scoped-mutations";
import { useGetExpert } from "@/services/experts/scoped-queries";
import { useQueryClient } from "@tanstack/react-query";
import { useSoulForm } from "./useSoulForm";

interface Args {
  expert: Expert;
  onClose: () => void;
}

export function useSoulDrawer({ expert, onClose }: Args) {
  const queryClient = useQueryClient();
  const { mutateAsync: updateSoul, isPending } = useUpdateExpertSoul();
  const atOpening = useGetExpert(expert.id, {
    query: { select: okData, refetchOnMount: "always" },
  });
  const form = useSoulForm({
    expert,
    read: { expert: atOpening.data, at: atOpening.dataUpdatedAt },
    onClose,
    send: async (soul) => {
      const response = await updateSoul({ expertId: expert.id, data: soul });
      if (response.status !== 200) throw new Error("The Soul wasn't saved");
      return response.data;
    },
    dropReads: () =>
      Promise.all(
        [getListExpertsQueryKey(), getGetExpertQueryKey(expert.id)].map(
          (queryKey) => queryClient.cancelQueries({ queryKey }),
        ),
      ),
    readAgain: () =>
      Promise.all([
        invalidateExpertRosterQueries(queryClient),
        queryClient.invalidateQueries({
          queryKey: getGetExpertQueryKey(expert.id),
        }),
      ]),
  });
  return { ...form, isPending };
}
