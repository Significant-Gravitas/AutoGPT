"use client";

import { useDeleteAdminCancelAWaitingCustomerSetup } from "@/app/api/__generated__/endpoints/admin/admin";
import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import { Text } from "@/components/atoms/Text/Text";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { describeFailure } from "../../../../failures";
import { useSending } from "../../../../useSending";
import { StaffDialog } from "../../../StaffDialog";
import { refreshSetups } from "../../../../refresh";

interface Props {
  setup: PendingCustomerSetup;
  onCanceled: () => void;
  onClose: () => void;
}

export function CancelSetupDialog({ setup, onCanceled, onClose }: Props) {
  const { toast } = useToast();
  const queryClient = useQueryClient();
  const { isSending, send } = useSending();
  const { mutateAsync } = useDeleteAdminCancelAWaitingCustomerSetup();
  const [error, setError] = useState<string | null>(null);

  function cancel() {
    void send(async () => {
      setError(null);
      try {
        await mutateAsync({ setupId: setup.id });
        toast({
          title: `Canceled the setup for ${setup.email}`,
          variant: "success",
        });
        onCanceled();
      } catch (cancelError) {
        setError(
          describeFailure(
            cancelError,
            "No answer came, so it isn't known whether the setup was canceled. Close this and look at the list.",
          ),
        );
      } finally {
        refreshSetups(queryClient);
      }
    });
  }

  return (
    <StaffDialog
      title="Cancel this setup?"
      maxWidth="30rem"
      error={error}
      keepLabel="Keep it"
      actionLabel="Cancel setup"
      isDestructive
      isSending={isSending}
      onAction={cancel}
      onClose={onClose}
    >
      <div className="flex flex-col gap-2">
        <Text variant="body" weight="medium" className="break-all">
          {setup.email}
        </Text>
        <Text variant="body" tone="secondary">
          {setup.gave_access
            ? "They get no plan, seats or credits, and organizations turn off for them, except one that has a plan."
            : "They get no plan, seats or credits from it."}
        </Text>
        {setup.credit_reference ? (
          <Text variant="body" tone="secondary" className="break-words">
            {`${setup.credit_reference} is free to use again.`}
          </Text>
        ) : null}
      </div>
    </StaffDialog>
  );
}
