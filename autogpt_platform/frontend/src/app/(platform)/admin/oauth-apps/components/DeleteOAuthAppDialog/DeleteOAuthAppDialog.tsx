"use client";

import type { AdminOAuthApp } from "@/app/api/__generated__/models/adminOAuthApp";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";

import { useDeleteOAuthApp } from "./useDeleteOAuthApp";

interface Props {
  app: AdminOAuthApp;
  onClose: () => void;
}

export function DeleteOAuthAppDialog({ app, onClose }: Props) {
  const { confirmDelete, isPending } = useDeleteOAuthApp({ app, onClose });

  return (
    <Dialog
      title={`Delete ${app.name}?`}
      styling={{ maxWidth: "28rem" }}
      controlled={{
        isOpen: true,
        set: (next) => {
          if (!next && !isPending) onClose();
        },
      }}
    >
      <Dialog.Content>
        <div className="flex flex-col gap-4 px-1">
          <Text variant="body" tone="body">
            Every account and computer signed in through this app is signed out,
            a connected computer within a minute, and the app stops working.
            This can&apos;t be undone.
          </Text>
          <div className="flex justify-end gap-2 pt-2">
            <Button variant="secondary" onClick={onClose} disabled={isPending}>
              Cancel
            </Button>
            <Button
              variant="destructive"
              loading={isPending}
              onClick={confirmDelete}
            >
              Delete app
            </Button>
          </div>
        </div>
      </Dialog.Content>
    </Dialog>
  );
}
