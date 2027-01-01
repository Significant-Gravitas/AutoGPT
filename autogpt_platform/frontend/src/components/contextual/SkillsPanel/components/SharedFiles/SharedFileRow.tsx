"use client";

import type { CopilotSharedFile } from "@/app/api/__generated__/models/copilotSharedFile";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { Delete02Icon } from "@hugeicons/core-free-icons";
import { formatSize } from "./helpers";
import { useSharedFileRow } from "./useSharedFileRow";

interface Props {
  file: CopilotSharedFile;
}

export function SharedFileRow({ file }: Props) {
  const { isDeleteOpen, setIsDeleteOpen, isDeleting, handleDelete } =
    useSharedFileRow(file.path);
  const usedBy = file.used_by ?? [];

  return (
    <li className="flex items-center justify-between gap-3 py-2">
      <div className="flex min-w-0 flex-col">
        <Text variant="small" weight="medium" className="break-all">
          {file.path}
        </Text>
        <Text variant="small" tone="muted">
          {formatSize(file.size_bytes)}
          {usedBy.length > 0 && ` · Used by ${usedBy.join(", ")}`}
        </Text>
      </div>
      <Button
        variant="icon"
        size="icon"
        onClick={() => setIsDeleteOpen(true)}
        aria-label={`Delete ${file.path}`}
      >
        <Icon icon={Delete02Icon} size={16} />
      </Button>
      <Dialog
        controlled={{ isOpen: isDeleteOpen, set: setIsDeleteOpen }}
        styling={{ maxWidth: "28rem" }}
        title="Delete shared file"
      >
        <Dialog.Content>
          <Text variant="body" className="break-all">
            Delete <strong>{file.path}</strong>? This can&apos;t be undone.
          </Text>
          <Dialog.Footer>
            <Button
              variant="secondary"
              disabled={isDeleting}
              onClick={() => setIsDeleteOpen(false)}
            >
              Keep it
            </Button>
            <Button
              variant="destructive"
              loading={isDeleting}
              onClick={handleDelete}
              data-testid="shared-file-confirm-delete"
            >
              Yes, delete
            </Button>
          </Dialog.Footer>
        </Dialog.Content>
      </Dialog>
    </li>
  );
}
