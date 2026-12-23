"use client";

import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { OrgResponse } from "@/app/api/__generated__/models/orgResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Select } from "@/components/atoms/Select/Select";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";

import { SHOW_DELETE_ORGANIZATION } from "./helpers";
import { useDangerZoneSection } from "./useDangerZoneSection";

interface Props {
  org: OrgResponse;
  members: OrgMemberResponse[];
  currentMember: OrgMemberResponse | null;
  onTransferred: () => void;
}

export function DangerZoneSection({
  org,
  members,
  currentMember,
  onTransferred,
}: Props) {
  const {
    isDeleteOpen,
    setIsDeleteOpen,
    isDeleting,
    handleDeleteConfirmed,
    transferableMembers,
    transferTarget,
    transferTargetId,
    setTransferTargetId,
    isTransferConfirmOpen,
    setIsTransferConfirmOpen,
    isTransferring,
    handleTransferConfirmed,
  } = useDangerZoneSection({ org, members, onTransferred });

  const showDelete = SHOW_DELETE_ORGANIZATION && !org.is_personal;
  const hasContent =
    org.is_personal || transferableMembers.length > 0 || showDelete;

  if (!currentMember?.is_owner || !hasContent) {
    return null;
  }

  return (
    <section
      className="flex flex-col gap-3 rounded-xl border border-error/20 p-4"
      data-testid="org-danger-zone"
    >
      <Text variant="h4" as="h2">
        Danger zone
      </Text>

      {org.is_personal ? (
        <Text variant="body" className="text-foreground-tertiary">
          This is your home organization. It cannot be deleted or transferred.
        </Text>
      ) : transferableMembers.length > 0 ? (
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex min-w-0 flex-1 basis-full flex-col sm:basis-0">
            <Text variant="body">Transfer ownership</Text>
            <Text variant="small" className="text-foreground-tertiary">
              Hand this organization to another member. You stay in it as an
              admin, and only the new owner can hand it back.
            </Text>
          </div>
          <Select
            id="transfer-owner"
            label="New owner"
            hideLabel
            size="small"
            wrapperClassName="!mb-0 min-w-0 flex-1 sm:w-48 sm:flex-none"
            placeholder="Select a member"
            value={transferTargetId ?? undefined}
            onValueChange={setTransferTargetId}
            options={transferableMembers.map((member) => ({
              value: member.user_id,
              label: member.name || member.email,
            }))}
          />
          <Button
            variant="secondary"
            disabled={!transferTarget}
            onClick={() => setIsTransferConfirmOpen(true)}
          >
            Transfer
          </Button>
        </div>
      ) : null}

      {showDelete ? (
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex min-w-0 flex-1 basis-full flex-col sm:basis-0">
            <Text variant="body">Delete this organization</Text>
            <Text variant="small" className="text-foreground-tertiary">
              Members lose access; financial records are retained.
            </Text>
          </div>
          <Button variant="destructive" onClick={() => setIsDeleteOpen(true)}>
            Delete organization
          </Button>
        </div>
      ) : null}

      <Dialog
        title={`Transfer ownership of ${org.name}?`}
        styling={{ maxWidth: "26rem" }}
        controlled={{
          isOpen: isTransferConfirmOpen,
          set: (open) => {
            if (!isTransferring) setIsTransferConfirmOpen(open);
          },
        }}
      >
        <Dialog.Content>
          <Text variant="body">
            {transferTarget?.name || transferTarget?.email} (
            {transferTarget?.email}) will become the owner of {org.name} and
            gain admin access. You will stop being the owner. Only{" "}
            {transferTarget?.name || transferTarget?.email} can transfer it
            back.
          </Text>
          <div className="flex justify-end gap-2 pt-4">
            <Button
              variant="secondary"
              onClick={() => setIsTransferConfirmOpen(false)}
              disabled={isTransferring}
            >
              Cancel
            </Button>
            <Button loading={isTransferring} onClick={handleTransferConfirmed}>
              Transfer ownership
            </Button>
          </div>
        </Dialog.Content>
      </Dialog>

      <Dialog
        title={`Delete ${org.name}?`}
        styling={{ maxWidth: "26rem" }}
        controlled={{
          isOpen: isDeleteOpen,
          set: (open) => {
            if (!isDeleting) setIsDeleteOpen(open);
          },
        }}
      >
        <Dialog.Content>
          <Text variant="body">
            This removes access for all {org.member_count} member
            {org.member_count === 1 ? "" : "s"}. This cannot be undone from the
            UI.
          </Text>
          <div className="flex justify-end gap-2 pt-4">
            <Button
              variant="secondary"
              onClick={() => setIsDeleteOpen(false)}
              disabled={isDeleting}
            >
              Cancel
            </Button>
            <Button
              variant="destructive"
              loading={isDeleting}
              onClick={handleDeleteConfirmed}
            >
              Delete organization
            </Button>
          </div>
        </Dialog.Content>
      </Dialog>
    </section>
  );
}
