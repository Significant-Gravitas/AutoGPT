import {
  getGetExpertQueryKey,
  getListExpertsQueryKey,
  useResetExpertBudgetWindow,
} from "@/app/api/__generated__/endpoints/experts/experts";
import { Expert } from "@/app/api/__generated__/models/expert";
import { toast } from "@/components/molecules/Toast/use-toast";
import { useQueryClient } from "@tanstack/react-query";
import { ShortSpendWindow } from "../../helpers";

export function useResetBudgetWindow(expert: Expert, window: ShortSpendWindow) {
  const queryClient = useQueryClient();
  const { mutate, isPending } = useResetExpertBudgetWindow({
    mutation: {
      onSuccess: () => {
        queryClient.invalidateQueries({
          queryKey: getGetExpertQueryKey(expert.id),
        });
        queryClient.invalidateQueries({ queryKey: getListExpertsQueryKey() });
        toast({ title: "Spend counter reset" });
      },
      onError: () => {
        toast({
          title: "Could not reset the counter",
          description: "Please try again.",
          variant: "destructive",
        });
      },
    },
  });

  function reset() {
    if (isPending) return;
    mutate({ expertId: expert.id, data: { window } });
  }

  return { reset, isPending };
}
