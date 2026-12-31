"use client";

import {
  useDeleteAdminDisableOrganizationAccess,
  useGetAdminGetOrganizationAccess,
} from "@/app/api/__generated__/endpoints/admin/admin";
import type { OwnedOrganizationAccess } from "@/app/api/__generated__/models/ownedOrganizationAccess";
import { okData } from "@/app/api/helpers";
import { Button } from "@/components/atoms/Button/Button";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { Alert, AlertDescription } from "@/components/molecules/Alert/Alert";
import { useStaffToast } from "../../useStaffToast";
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { describeFailure } from "../../failures";
import { describeTurnedOff, describeWaitingSetup } from "../../helpers";
import { refreshSetups } from "../../refresh";
import { useSending } from "../../useSending";
import { AccountStandsNow, LINK_MESSAGE_MS } from "../AccountStandsNow";
import { StaffDialog } from "../StaffDialog";

interface Props {
  userID: string;
  email: string;
  onClose: () => void;
}

export function TurnAccountOffDialog({ userID, email, onClose }: Props) {
  const { toast } = useStaffToast();
  const queryClient = useQueryClient();
  const { isSending, send } = useSending();
  const { mutateAsync } = useDeleteAdminDisableOrganizationAccess();
  const [error, setError] = useState<string | null>(null);
  const statusQuery = useGetAdminGetOrganizationAccess(userID, {
    query: { select: okData, staleTime: 0 },
  });
  const status = statusQuery.data;
  const waitingSetup = describeWaitingSetup(status);

  function turnOff() {
    void send(async () => {
      setError(null);
      try {
        const after = okData(await mutateAsync({ userId: userID }));
        // Read after the switch, so somebody can have come between.
        const isOnAgain = !!after?.grant;
        const stillWaiting = describeWaitingSetup(after);
        toast({
          ...(isOnAgain
            ? {
                title: `Organizations were turned off for ${email}, but somebody turned them on again meanwhile.`,
                description: (
                  <>
                    <AccountStandsNow userID={userID} />
                    {stillWaiting ? ` ${stillWaiting}` : null}
                  </>
                ),
                duration: LINK_MESSAGE_MS,
              }
            : describeTurnedOff(email, after)),
          variant: "success",
        });
        onClose();
      } catch (turnError) {
        setError(
          describeFailure(
            turnError,
            `No answer came, so it isn't known whether organizations are off for ${email}. Try again: doing it twice changes nothing.`,
          ),
        );
      } finally {
        refreshSetups(queryClient);
      }
    });
  }

  return (
    <StaffDialog
      title="Turn organizations off for this account?"
      maxWidth="34rem"
      error={error}
      keepLabel="Cancel"
      actionLabel="Turn off"
      isOff={!status}
      isSending={isSending}
      onAction={turnOff}
      onClose={onClose}
    >
      <div className="flex flex-col gap-3">
        <Text variant="body" weight="medium" className="break-all">
          {email}
        </Text>
        <Text variant="body" tone="secondary">
          Their organization settings and switcher disappear within a minute,
          unless an organization they belong to stays on. Memberships and data
          are kept, so turning it back on restores everything.
        </Text>
        {status ? (
          <Text variant="body" tone="secondary" className="break-words">
            {describeOwned(status.owned_organizations)}
          </Text>
        ) : statusQuery.isError ? (
          <div className="flex items-center justify-between gap-3">
            <Text variant="body" tone="secondary">
              {"Couldn't load the team organizations they own."}
            </Text>
            <Button
              type="button"
              variant="secondary"
              size="small"
              onClick={() => void statusQuery.refetch()}
              className="shrink-0"
            >
              Retry
            </Button>
          </div>
        ) : (
          <Skeleton className="h-5 w-3/4 rounded" />
        )}
        {waitingSetup ? (
          <Alert variant="warning">
            <AlertDescription>{waitingSetup}</AlertDescription>
          </Alert>
        ) : null}
      </div>
    </StaffDialog>
  );
}

function describeOwned(owned: OwnedOrganizationAccess[]) {
  const names = owned.filter((org) => org.enabled).map((org) => org.org_name);
  if (names.length === 0) return "They own no team organization that is on.";
  const which =
    names.length === 1
      ? "the team organization they own"
      : "the team organizations they own";
  return `This also turns off ${which}: ${names.join(", ")}. Organizations they only belong to stay on.`;
}
