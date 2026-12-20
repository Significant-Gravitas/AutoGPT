import {
  getListCollectionRulesQueryKey,
  useDeleteCollectionRule,
  useListCollectionRules,
  useUpdateCollectionRule,
} from "@/app/api/__generated__/endpoints/collections/collections";
import { okData } from "@/app/api/helpers";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { useQueryClient } from "@tanstack/react-query";

export function useRulesPanel(collectionID: string) {
  const queryClient = useQueryClient();
  const { toast } = useToast();
  const rules = useListCollectionRules(collectionID, {
    query: { select: okData },
  });
  const mutation = {
    onSuccess: () =>
      queryClient.invalidateQueries({
        queryKey: getListCollectionRulesQueryKey(collectionID),
      }),
    onError: () =>
      toast({ title: "Couldn't change the rule", variant: "destructive" }),
  };
  const update = useUpdateCollectionRule({ mutation });
  const remove = useDeleteCollectionRule({ mutation });

  return {
    rules: rules.data ?? [],
    isLoading: rules.isLoading,
    error: rules.error,
    retry: () => rules.refetch(),
    setEnabled(ruleID: string, enabled: boolean) {
      update.mutate({
        collectionId: collectionID,
        ruleId: ruleID,
        data: { enabled },
      });
    },
    setLimit(ruleID: string, cents: number | null) {
      update.mutate({
        collectionId: collectionID,
        ruleId: ruleID,
        data: { monthly_cap_cents: cents },
      });
    },
    deleteRule(ruleID: string) {
      remove.mutate({ collectionId: collectionID, ruleId: ruleID });
    },
  };
}
