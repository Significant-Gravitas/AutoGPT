"use client";

import {
  getGetAdminGetOrganizationAccessQueryKey,
  getGetAdminListOrganizationAccessQueryKey,
  useDeleteAdminDisableOrganizationAccess,
  useGetAdminGetOrganizationAccess,
  usePutAdminEnableOrganizationAccess,
} from "@/app/api/__generated__/endpoints/admin/admin";
import { okData } from "@/app/api/helpers";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { useQueryClient } from "@tanstack/react-query";
import { refreshTeamOrgs } from "../../../organizations/components/TeamPlans/helpers";
import {
  describeOwnedTurnedOn,
  describeWaitingSetup,
} from "../../../organizations/helpers";
import { getErrorMessage } from "../../helpers";

export function useOrgAccessControl(userId: string) {
  const { toast } = useToast();
  const queryClient = useQueryClient();
  const statusQuery = useGetAdminGetOrganizationAccess(userId, {
    query: { select: okData },
  });
  const enableMutation = usePutAdminEnableOrganizationAccess();
  const disableMutation = useDeleteAdminDisableOrganizationAccess();

  function refresh() {
    void queryClient.invalidateQueries({
      queryKey: getGetAdminGetOrganizationAccessQueryKey(userId),
    });
    void queryClient.invalidateQueries({
      queryKey: getGetAdminListOrganizationAccessQueryKey().slice(0, 1),
    });
    refreshTeamOrgs(queryClient);
  }

  async function run<T>(action: () => Promise<T>, failure: string) {
    try {
      return { ok: true as const, result: await action() };
    } catch (error) {
      toast({
        title: failure,
        description: getErrorMessage(error),
        variant: "destructive",
      });
      return { ok: false as const };
    } finally {
      refresh();
    }
  }

  async function enable() {
    const outcome = await run(
      () => enableMutation.mutateAsync({ userId, data: { note: null } }),
      "Couldn't turn organizations on",
    );
    if (!outcome.ok) return false;
    const status = okData(outcome.result);
    if (status) {
      toast({
        title: `Organizations are on for ${status.email}`,
        description: describeOwnedTurnedOn(status.owned_organizations),
        variant: "success",
      });
    }
    return true;
  }

  async function disable() {
    const outcome = await run(
      () => disableMutation.mutateAsync({ userId }),
      "Couldn't turn organizations off",
    );
    if (!outcome.ok) return false;
    const status = okData(outcome.result);
    const waitingSetup = describeWaitingSetup(status);
    if (status && waitingSetup) {
      toast({
        title: `Organizations are off for ${status.email}`,
        description: waitingSetup,
        variant: "success",
      });
    }
    return true;
  }

  return {
    status: statusQuery.data,
    isLoading: statusQuery.isLoading,
    retry: () => void statusQuery.refetch(),
    enable,
    disable,
    isSaving: enableMutation.isPending || disableMutation.isPending,
  };
}
