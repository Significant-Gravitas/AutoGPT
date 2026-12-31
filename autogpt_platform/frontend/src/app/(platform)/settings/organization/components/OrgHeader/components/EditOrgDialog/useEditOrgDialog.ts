"use client";

import { zodResolver } from "@hookform/resolvers/zod";
import { useState } from "react";
import { useForm } from "react-hook-form";
import { z } from "zod";

import { usePatchV2UpdateOrganization } from "@/app/api/__generated__/endpoints/orgs/orgs";
import type { OrgResponse } from "@/app/api/__generated__/models/orgResponse";
import { companyAboutSchema } from "@/components/contextual/CompanyAboutField/helpers";
import { toast } from "@/components/molecules/Toast/use-toast";

import { saveFailure } from "./helpers";
import { useShowSavedOrg } from "../../../../useShowSavedOrg";

const editOrgSchema = z.object({
  name: z
    .string()
    .trim()
    .min(1, "Enter a name.")
    .max(100, "Keep the name under 100 letters."),
  about: companyAboutSchema,
});

type EditOrgValues = z.infer<typeof editOrgSchema>;

interface Args {
  org: OrgResponse;
  onClose: () => void;
  onSaved: () => void;
}

export function useEditOrgDialog({ org, onClose, onSaved }: Args) {
  const showSavedOrg = useShowSavedOrg(org.id);
  const [isDiscarding, setIsDiscarding] = useState(false);
  // What it opened with: only what was changed since is sent.
  const [before] = useState({ name: org.name, about: org.description ?? "" });
  const form = useForm<EditOrgValues>({
    resolver: zodResolver(editOrgSchema),
    defaultValues: before,
    mode: "onChange",
  });
  const {
    mutate: updateOrg,
    isPending: isSaving,
    error,
  } = usePatchV2UpdateOrganization();
  const { isDirty, isValid } = form.formState;

  function handleSubmit({ name, about }: EditOrgValues) {
    const isRenamed = name !== before.name;
    const isAboutChanged = about !== before.about;
    if (!isRenamed && !isAboutChanged) {
      onClose();
      return;
    }
    updateOrg(
      {
        orgId: org.id,
        data: {
          name: isRenamed ? name : undefined,
          // Empty clears it.
          description: isAboutChanged ? about : undefined,
        },
      },
      {
        onSuccess: (response) => {
          const saved = response.data as OrgResponse;
          showSavedOrg({ name: saved.name, description: saved.description });
          toast({
            title: isAboutChanged ? "Organization updated" : "Name saved",
            variant: "success",
          });
          onClose();
          onSaved();
        },
      },
    );
  }

  function handleClose() {
    if (isSaving) return;
    if (isDiscarding) setIsDiscarding(false);
    else if (isDirty) setIsDiscarding(true);
    else onClose();
  }

  return {
    form,
    isSaving,
    failure: error && !isSaving ? saveFailure(error) : null,
    isDirty,
    canSave: isDirty && isValid,
    isDiscarding,
    keepEditing: () => setIsDiscarding(false),
    handleSubmit,
    handleClose,
  };
}
