"use client";

import { Dialog } from "@/components/molecules/Dialog/Dialog";

import { DuplicateForm, type DuplicateFormProps } from "./DuplicateForm";

interface Props extends DuplicateFormProps {
  isOpen: boolean;
  setIsOpen: (isOpen: boolean) => void;
}

/** In a company a copy can go to any of the person's teams, so it asks. */
export function DuplicateWorkflowDialog({ isOpen, setIsOpen, ...form }: Props) {
  return (
    <Dialog
      title="Duplicate workflow"
      styling={{ maxWidth: "32rem" }}
      controlled={{ isOpen, set: setIsOpen }}
    >
      <Dialog.Content>
        <DuplicateForm {...form} />
      </Dialog.Content>
    </Dialog>
  );
}
