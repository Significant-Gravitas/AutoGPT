import { useExpertAvatarPicker } from "@/components/molecules/ExpertAvatarPicker/useExpertAvatarPicker";
import { useState, type FormEvent } from "react";
import type { AttachmentDraft } from "./components/AttachmentField/helpers";
import {
  budgetErrorFor,
  formForRole,
  toCreateRequest,
  type CreateExpertForm,
} from "./helpers";
import { useCreateExpert } from "./useCreateExpert";

interface Args {
  initialRole?: string | null;
}

export function useCreateExpertDialog({ initialRole }: Args) {
  const [form, setForm] = useState(() => formForRole(initialRole));
  const [view, setView] = useState<"basic" | "advanced">("basic");
  // The advanced view searches the marketplace and library as soon as it
  // renders, so it is only mounted once asked for. After that it stays, to
  // keep what was typed there when the user steps back.
  const [hasOpenedAdvanced, setHasOpenedAdvanced] = useState(false);
  const [workflows, setWorkflows] = useState<AttachmentDraft[]>([]);
  const [skills, setSkills] = useState<AttachmentDraft[]>([]);
  const [hasTriedToCreate, setHasTriedToCreate] = useState(false);
  // The starting avatar follows the area alone: seeding it with the name too
  // would swap the picture on every keystroke.
  const avatar = useExpertAvatarPicker({ name: "", category: form.category });
  const { create, isCreating } = useCreateExpert();

  const trimmedName = form.name.trim();
  const budgetError = budgetErrorFor(form);

  function update(changes: Partial<CreateExpertForm>) {
    setForm((current) => ({ ...current, ...changes }));
  }

  function openAdvanced() {
    setHasOpenedAdvanced(true);
    setView("advanced");
  }

  function submit(event: FormEvent) {
    event.preventDefault();
    if (!trimmedName || avatar.isUploading || isCreating) return;
    if (budgetError) {
      // The amount to fix is on the advanced view, wherever Create was hit.
      setHasTriedToCreate(true);
      openAdvanced();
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
    hasOpenedAdvanced,
    openAdvanced,
    openBasic: () => setView("basic"),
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
