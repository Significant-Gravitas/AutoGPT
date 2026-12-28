"use client";

import { useDeleteAdminCancelAWaitingCustomerSetup } from "@/app/api/__generated__/endpoints/admin/admin";
import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { getErrorMessage } from "../../../../helpers";
import { refreshSetups } from "../../helpers";

export function useCancelSetupDialog(setup: PendingCustomerSetup) {
  const { toast } = useToast();
  const queryClient = useQueryClient();
  const [isOpen, setIsOpen] = useState(false);
  const cancelMutation = useDeleteAdminCancelAWaitingCustomerSetup();

  async function confirm() {
    try {
      await cancelMutation.mutateAsync({ setupId: setup.id });
      toast({
        title: `Canceled the setup for ${setup.email}`,
        variant: "success",
      });
    } catch (error) {
      toast({
        title: "Couldn't cancel the setup",
        description: getErrorMessage(error),
        variant: "destructive",
      });
    }
    setIsOpen(false);
    refreshSetups(queryClient);
  }

  return {
    isOpen,
    setIsOpen,
    isCanceling: cancelMutation.isPending,
    confirm,
  };
}
