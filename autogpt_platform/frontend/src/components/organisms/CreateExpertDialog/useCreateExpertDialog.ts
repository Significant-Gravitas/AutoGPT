import { useExpertAvatarPicker } from "@/components/molecules/ExpertAvatarPicker/useExpertAvatarPicker";
import { useState, type FormEvent, type SetStateAction } from "react";
import {
  updateScope,
  type AttachmentDraft,
  type AttachmentsByScope,
} from "./components/AttachmentField/helpers";
import {
  budgetErrorFor,
  formForRole,
  toCreateRequest,
  type CreateExpertForm,
} from "./helpers";
import type { useCreateExpert } from "./useCreateExpert";
import type { CreateExpertView } from "./useCreateExpertView";

interface Args {
  initialRole?: string | null;
  view: CreateExpertView;
  onViewChange: (view: CreateExpertView) => void;
  creation: ReturnType<typeof useCreateExpert>;
}

export function useCreateExpertDialog({
  initialRole,
  view,
  onViewChange,
  creation,
}: Args) {
  const [form, setForm] = useState(() => formForRole(initialRole));
  const [{ workflows, skills }, setAttachments] = useState<AttachmentsByScope>({
    workflows: [],
    skills: [],
  });
  const [hasTriedToCreate, setHasTriedToCreate] = useState(false);
  // The starting avatar follows the area alone: seeding it with the name too
  // would swap the picture on every keystroke.
  const avatar = useExpertAvatarPicker({ name: "", category: form.category });
  const { create, isCreating } = creation;

  const trimmedName = form.name.trim();
  const budgetError = budgetErrorFor(form);

  function update(changes: Partial<CreateExpertForm>) {
    setForm((current) => ({ ...current, ...changes }));
  }

  function setWorkflows(update: SetStateAction<AttachmentDraft[]>) {
    setAttachments((current) => updateScope(current, "workflows", update));
  }

  function setSkills(update: SetStateAction<AttachmentDraft[]>) {
    setAttachments((current) => updateScope(current, "skills", update));
  }

  function submit(event: FormEvent) {
    event.preventDefault();
    if (!trimmedName || avatar.isUploading || isCreating) return;
    if (budgetError) {
      // The amount to fix is on the advanced view, wherever Create was hit.
      setHasTriedToCreate(true);
      onViewChange("advanced");
      return;
    }
    const attachments = [...workflows, ...skills];
    void create(
      toCreateRequest(form, avatar.selectedUrl, attachments),
      attachments,
    );
  }

  return {
    form,
    update,
    view,
    openView: onViewChange,
    avatar,
    workflows,
    setWorkflows,
    skills,
    setSkills,
    trimmedName,
    // Left alone while the amount is still being typed for the first time.
    budgetError:
      hasTriedToCreate || form.customBudget.trim() ? budgetError : null,
    canCreate: Boolean(trimmedName) && !avatar.isUploading,
    isCreating,
    submit,
  };
}
