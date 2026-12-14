"use client";

import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { CreateExpertForm } from "./components/CreateExpertForm";

interface Props {
  open: boolean;
  onClose: () => void;
  /** A role id from a `?role=` link, to open the form on that role. */
  initialRole?: string | null;
}

export function CreateExpertDialog({ open, onClose, initialRole }: Props) {
  return (
    <Dialog
      title="Create an Expert"
      styling={{ maxWidth: "32rem" }}
      controlled={{
        isOpen: open,
        set: (next) => {
          if (!next) onClose();
        },
      }}
    >
      <Dialog.Content>
        <CreateExpertForm initialRole={initialRole} onCancel={onClose} />
      </Dialog.Content>
    </Dialog>
  );
}
