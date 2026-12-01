"use client";

import { Dialog } from "@/components/molecules/Dialog/Dialog";

import { RegisteredAppCredentials } from "./components/RegisteredAppCredentials";
import { RegisterOAuthAppForm } from "./components/RegisterOAuthAppForm";
import { useRegisterOAuthAppForm } from "./useRegisterOAuthAppForm";

interface Props {
  open: boolean;
  onOpenChange: (open: boolean) => void;
}

export function RegisterOAuthAppDialog({ open, onOpenChange }: Props) {
  const { form, registered, isPending, handleSubmit, handleClose } =
    useRegisterOAuthAppForm({ onClose: () => onOpenChange(false) });

  return (
    <Dialog
      title={
        registered ? `Registered ${registered.name}` : "Register an OAuth app"
      }
      styling={{ maxWidth: "38rem" }}
      forceOpen={Boolean(registered?.client_secret)}
      controlled={{
        isOpen: open,
        set: (next) => {
          if (next) {
            onOpenChange(true);
            return;
          }
          if (isPending) return;
          handleClose();
        },
      }}
    >
      <Dialog.Content>
        {registered ? (
          <RegisteredAppCredentials app={registered} onClose={handleClose} />
        ) : (
          <RegisterOAuthAppForm
            form={form}
            onSubmit={handleSubmit}
            isPending={isPending}
          />
        )}
      </Dialog.Content>
    </Dialog>
  );
}
