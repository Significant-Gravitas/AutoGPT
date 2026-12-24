"use client";

import type { AdminOAuthApp } from "@/app/api/__generated__/models/adminOAuthApp";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";

interface Props {
  app: AdminOAuthApp;
  isPending: boolean;
  onConfirm: () => void;
  onClose: () => void;
}

export function TurnOffOAuthAppDialog({
  app,
  isPending,
  onConfirm,
  onClose,
}: Props) {
  return (
    <Dialog
      title={`Turn off ${app.name}?`}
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
            While it&apos;s off nobody can sign in through this app, and
            everything signed in through it stops working within a minute,
            connected computers included. Turn it on again to let them back in.
          </Text>
          <div className="flex justify-end gap-2 pt-2">
            <Button variant="secondary" onClick={onClose} disabled={isPending}>
              Cancel
            </Button>
            <Button variant="primary" loading={isPending} onClick={onConfirm}>
              Turn off
            </Button>
          </div>
        </div>
      </Dialog.Content>
    </Dialog>
  );
}
