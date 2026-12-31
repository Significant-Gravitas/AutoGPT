"use client";

import type { OrgResponse } from "@/app/api/__generated__/models/orgResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Dialog } from "@/components/molecules/Dialog/Dialog";

import { EditOrgForm } from "./components/EditOrgForm";
import { LogoField } from "./components/LogoField/LogoField";
import { useEditOrgDialog } from "./useEditOrgDialog";

interface Props {
  org: OrgResponse;
  isOpen: boolean;
  onClose: () => void;
  onSaved: () => void;
}

export function EditOrgDialog({ org, isOpen, onClose, onSaved }: Props) {
  const edit = useEditOrgDialog({ org, onClose, onSaved });

  return (
    <Dialog
      title={edit.isDiscarding ? "Discard your changes?" : `Edit ${org.name}`}
      styling={{ maxWidth: "35rem" }}
      forceOpen={isOpen && edit.isSaving}
      controlled={{
        isOpen,
        set: (open) => {
          if (!open) edit.handleClose();
        },
      }}
    >
      <Dialog.Content>
        {edit.isDiscarding ? (
          <div className="flex flex-col gap-2 lg:flex-row-reverse">
            <Button onClick={onClose}>Discard</Button>
            <Button variant="secondary" onClick={edit.keepEditing}>
              Keep editing
            </Button>
          </div>
        ) : (
          <div className="flex flex-col gap-5 px-1">
            <LogoField org={org} onSaved={onSaved} />
            <EditOrgForm orgName={org.name} edit={edit} />
          </div>
        )}
      </Dialog.Content>
    </Dialog>
  );
}
