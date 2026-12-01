"use client";

import {
  getGetV2ListUserOrganizationsQueryKey,
  getV2ListUserOrganizations,
  usePostV2CreateOrganization,
} from "@/app/api/__generated__/endpoints/orgs/orgs";
import { toast } from "@/components/molecules/Toast/use-toast";
import { useOrgTeamStore } from "@/services/org-team/store";
import { useQueryClient } from "@tanstack/react-query";
import * as React from "react";
import { useOrgTeamSwitcher } from "../../OrgTeamSwitcher/useOrgTeamSwitcher";

export const ORG_SLUG_PATTERN = /^[a-z0-9][a-z0-9-]*$/;

export function slugifyOrgName(name: string): string {
  return name
    .toLowerCase()
    .trim()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 100);
}

let orgListRefreshSeq = 0;

interface UseCreateOrganizationFormArgs {
  open: boolean;
  onOpenChange: (open: boolean) => void;
}

export function useCreateOrganizationForm({
  open,
  onOpenChange,
}: UseCreateOrganizationFormArgs) {
  const [name, setName] = React.useState("");
  const [slug, setSlug] = React.useState("");
  const [description, setDescription] = React.useState("");
  const [isSlugEdited, setIsSlugEdited] = React.useState(false);
  const [hasEditedSlugSource, setHasEditedSlugSource] = React.useState(false);
  const [hasSubmitted, setHasSubmitted] = React.useState(false);
  const [submitError, setSubmitError] = React.useState<string | null>(null);

  const queryClient = useQueryClient();
  const { switchOrg } = useOrgTeamSwitcher();
  const { mutateAsync: createOrganization, isPending } =
    usePostV2CreateOrganization();

  function resetForm() {
    setName("");
    setSlug("");
    setDescription("");
    setIsSlugEdited(false);
    setHasEditedSlugSource(false);
    setHasSubmitted(false);
    setSubmitError(null);
  }

  React.useEffect(() => {
    if (open) {
      resetForm();
    }
  }, [open]);

  const trimmedName = name.trim();
  const trimmedSlug = slug.trim();

  const nameError =
    hasSubmitted && trimmedName.length === 0 ? "Name is required" : undefined;

  const slugError =
    (hasSubmitted || hasEditedSlugSource) && trimmedSlug.length === 0
      ? "Slug is required"
      : trimmedSlug.length > 0 && !ORG_SLUG_PATTERN.test(trimmedSlug)
        ? "Start with a lowercase letter or number, then lowercase letters, numbers, or hyphens"
        : undefined;

  function handleOpenChange(nextOpen: boolean) {
    if (!nextOpen && !isPending) {
      resetForm();
      onOpenChange(false);
    }
  }

  function handleNameChange(event: React.ChangeEvent<HTMLInputElement>) {
    const nextName = event.target.value;
    setName(nextName);
    if (!isSlugEdited) {
      setSlug(slugifyOrgName(nextName));
    }
    setHasEditedSlugSource(true);
    if (submitError) setSubmitError(null);
  }

  function handleSlugChange(event: React.ChangeEvent<HTMLInputElement>) {
    const nextSlug = event.target.value;
    setSlug(nextSlug);
    setIsSlugEdited(nextSlug.length > 0);
    setHasEditedSlugSource(true);
    if (submitError) setSubmitError(null);
  }

  function handleDescriptionChange(
    event: React.ChangeEvent<HTMLInputElement | HTMLTextAreaElement>,
  ) {
    setDescription(event.target.value);
    if (submitError) setSubmitError(null);
  }

  async function handleSubmit(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setHasSubmitted(true);
    setSubmitError(null);

    if (trimmedName.length === 0 || !ORG_SLUG_PATTERN.test(trimmedSlug)) {
      return;
    }

    const trimmedDescription = description.trim();

    try {
      const response = await createOrganization({
        data: {
          name: trimmedName,
          slug: trimmedSlug,
          ...(trimmedDescription ? { description: trimmedDescription } : {}),
        },
      });

      if (response.status !== 200) {
        setSubmitError("Failed to create organization");
        return;
      }

      const newOrg = response.data;
      const refreshSeq = ++orgListRefreshSeq;
      const { orgs: currentOrgs, setOrgs } = useOrgTeamStore.getState();
      setOrgs([...currentOrgs.filter((org) => org.id !== newOrg.id), newOrg]);
      switchOrg(newOrg.id);

      void queryClient.invalidateQueries({
        queryKey: getGetV2ListUserOrganizationsQueryKey(),
      });
      void getV2ListUserOrganizations()
        .then((listResponse) => {
          const storeState = useOrgTeamStore.getState();
          if (
            refreshSeq === orgListRefreshSeq &&
            storeState.activeOrgID !== null &&
            storeState.orgs.length > 0 &&
            listResponse.status === 200 &&
            listResponse.data.some((org) => org.id === newOrg.id)
          ) {
            storeState.setOrgs(listResponse.data);
          }
        })
        .catch(() => {
          // Store already includes the created org from POST /api/orgs.
        });

      toast({ title: "Organization created", variant: "success" });
      resetForm();
      onOpenChange(false);
    } catch (error) {
      setSubmitError(
        error instanceof Error
          ? error.message
          : "Failed to create organization",
      );
    }
  }

  const canSubmit =
    !isPending && trimmedName.length > 0 && ORG_SLUG_PATTERN.test(trimmedSlug);

  return {
    name,
    slug,
    description,
    nameError,
    slugError,
    submitError,
    isPending,
    canSubmit,
    handleOpenChange,
    handleNameChange,
    handleSlugChange,
    handleDescriptionChange,
    handleSubmit,
  };
}
