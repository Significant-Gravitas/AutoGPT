"use client";

import type { APIKeyPermission } from "@/app/api/__generated__/models/aPIKeyPermission";
import { Dialog } from "@/components/molecules/Dialog/Dialog";

import { RegisteredAppCredentials } from "./components/RegisteredAppCredentials";
import { RegisterOAuthAppForm } from "./components/RegisterOAuthAppForm";
import { useRegisterOAuthAppForm } from "./useRegisterOAuthAppForm";

interface Props {
  // The permissions ticked when the form opens.
  scopes: APIKeyPermission[];
  onClose: () => void;
}

export function RegisterOAuthAppDialog({ scopes, onClose }: Props) {
  const { form, registered, isPending, handleSubmit } = useRegisterOAuthAppForm(
    { scopes },
  );

  return (
    <Dialog
      title={
        registered ? `Registered ${registered.name}` : "Register an OAuth app"
      }
      styling={{ maxWidth: "38rem" }}
      forceOpen={Boolean(registered?.client_secret)}
      controlled={{
        isOpen: true,
        set: (next) => {
          if (!next && !isPending) onClose();
        },
      }}
    >
      <Dialog.Content>
        {registered ? (
          <RegisteredAppCredentials app={registered} onClose={onClose} />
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
