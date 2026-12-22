"use client";

import {
  getGetAdminListAnAccountSTeamOrganizationsQueryKey,
  useDeleteAdminDisableATeamOrganizationSAccess,
  usePutAdminEnableATeamOrganizationSAccess,
} from "@/app/api/__generated__/endpoints/admin/admin";
import type { OrgPlanSummary } from "@/app/api/__generated__/models/orgPlanSummary";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { getErrorMessage } from "../../../../helpers";

export function useOrganizationsSwitch(org: OrgPlanSummary) {
  const { toast } = useToast();
  const queryClient = useQueryClient();
  const [isConfirmOpen, setIsConfirmOpen] = useState(false);
  const [saving, setSaving] = useState<boolean | null>(null);
  const enableMutation = usePutAdminEnableATeamOrganizationSAccess();
  const disableMutation = useDeleteAdminDisableATeamOrganizationSAccess();
  const isSaving = saving !== null;

  async function save(on: boolean) {
    setSaving(on);
    try {
      if (on) {
        await enableMutation.mutateAsync({
          orgId: org.org_id,
          data: { note: null },
        });
      } else {
        await disableMutation.mutateAsync({ orgId: org.org_id });
      }
    } catch (error) {
      setSaving(null);
      toast({
        title: `Couldn't turn organizations ${on ? "on" : "off"} for ${org.name}`,
        description: getErrorMessage(error),
        variant: "destructive",
      });
      return false;
    }
    await queryClient.invalidateQueries({
      queryKey: getGetAdminListAnAccountSTeamOrganizationsQueryKey(),
    });
    setSaving(null);
    toast({
      title: `Organizations are ${on ? "on" : "off"} for ${org.name}`,
      variant: "success",
    });
    return true;
  }

  function change(on: boolean) {
    if (on) {
      void save(true);
      return;
    }
    setIsConfirmOpen(true);
  }

  async function turnOff() {
    if (await save(false)) setIsConfirmOpen(false);
  }

  function setConfirmOpen(open: boolean) {
    if (!isSaving) setIsConfirmOpen(open);
  }

  return {
    isOn: saving ?? org.access_enabled,
    isSaving,
    change,
    turnOff,
    isConfirmOpen,
    setConfirmOpen,
  };
}
