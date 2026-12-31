"use client";

import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";

interface Props {
  member: OrgMemberResponse | null;
  isRemoving: boolean;
  onCancel: () => void;
  onConfirm: () => void;
}

export function RemoveMemberDialog({
  member,
  isRemoving,
  onCancel,
  onConfirm,
}: Props) {
  return (
    <Dialog
      title="Remove member"
      styling={{ maxWidth: "26rem" }}
      controlled={{
        isOpen: Boolean(member),
        set: (open) => {
          if (!open && !isRemoving) onCancel();
        },
      }}
    >
      <Dialog.Content>
        <Text variant="body">
          Remove{" "}
          {member?.name ? `${member.name} (${member.email})` : member?.email}{" "}
          from this organization? Workflows others here use go to its owner or a
          teammate. Everything else they have here, including their chats,
          files, runs and experts, is deleted. This can&apos;t be undone.
        </Text>
        <div className="flex justify-end gap-2 pt-4">
          <Button variant="secondary" onClick={onCancel} disabled={isRemoving}>
            Cancel
          </Button>
          <Button
            variant="destructive"
            loading={isRemoving}
            onClick={onConfirm}
          >
            Remove member
          </Button>
        </div>
      </Dialog.Content>
    </Dialog>
  );
}
