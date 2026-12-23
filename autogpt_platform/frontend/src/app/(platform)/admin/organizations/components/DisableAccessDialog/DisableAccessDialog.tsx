"use client";

import type { OwnedOrganizationAccess } from "@/app/api/__generated__/models/ownedOrganizationAccess";
import { Button } from "@/components/atoms/Button/Button";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { Alert, AlertDescription } from "@/components/molecules/Alert/Alert";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { describeOwnedOrganizations } from "./helpers";
import { useDisableAccessDialog } from "./useDisableAccessDialog";

interface Props {
  userId: string;
  email: string;
  isDisabling: boolean;
  onConfirm: () => Promise<boolean>;
}

export function DisableAccessDialog({
  userId,
  email,
  isDisabling,
  onConfirm,
}: Props) {
  const dialog = useDisableAccessDialog({ userId, onConfirm });

  return (
    <Dialog
      title={`Turn organizations off for ${email}?`}
      styling={{ maxWidth: "440px" }}
      controlled={{ isOpen: dialog.isOpen, set: dialog.setIsOpen }}
    >
      <Dialog.Trigger>
        <Button variant="secondary" size="small">
          Turn off
        </Button>
      </Dialog.Trigger>
      <Dialog.Content>
        <div className="flex flex-col gap-3">
          <Text variant="body" tone="secondary">
            Their organization settings and switcher disappear within a minute,
            unless an organization they belong to stays on. Memberships and data
            are kept, so turning it back on restores everything.
          </Text>
          <OwnedOrganizations
            owned={dialog.owned}
            isLoading={dialog.isLoadingOwned}
          />
          {dialog.waitingSetup ? (
            <Alert variant="warning">
              <AlertDescription>{dialog.waitingSetup}</AlertDescription>
            </Alert>
          ) : null}
        </div>
        <Dialog.Footer>
          <Button
            variant="secondary"
            size="small"
            disabled={isDisabling}
            onClick={() => dialog.setIsOpen(false)}
          >
            Cancel
          </Button>
          <Button
            variant="primary"
            size="small"
            loading={isDisabling}
            onClick={() => void dialog.confirm()}
          >
            Turn off
          </Button>
        </Dialog.Footer>
      </Dialog.Content>
    </Dialog>
  );
}

interface OwnedProps {
  owned: OwnedOrganizationAccess[] | undefined;
  isLoading: boolean;
}

function OwnedOrganizations({ owned, isLoading }: OwnedProps) {
  if (isLoading) return <Skeleton className="h-5 w-3/4 rounded" />;
  return (
    <Text variant="body" tone="secondary">
      {owned
        ? describeOwnedOrganizations(owned)
        : "Couldn't load the team organizations they own."}
    </Text>
  );
}
