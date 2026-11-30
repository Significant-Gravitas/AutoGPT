"use client";

import {
  getGetV2ListUserOrganizationsQueryKey,
  getV2ListUserOrganizations,
  usePostV2CreateOrganization,
} from "@/app/api/__generated__/endpoints/orgs/orgs";
import { Button } from "@/components/atoms/Button/Button";
import { Input } from "@/components/atoms/Input/Input";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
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

const AccountMenuCreateOrgContext = React.createContext<(() => void) | null>(
  null,
);

export const AccountMenuCreateOrgProvider =
  AccountMenuCreateOrgContext.Provider;

export function useAccountMenuCreateOrg() {
  return React.useContext(AccountMenuCreateOrgContext);
}

interface Props {
  open: boolean;
  onOpenChange: (open: boolean) => void;
}

export function CreateOrganizationDialog({ open, onOpenChange }: Props) {
  const [name, setName] = React.useState("");
  const [slug, setSlug] = React.useState("");
  const [description, setDescription] = React.useState("");
  const [isSlugEdited, setIsSlugEdited] = React.useState(false);
  const [hasSubmitted, setHasSubmitted] = React.useState(false);
  const [submitError, setSubmitError] = React.useState<string | null>(null);

  const queryClient = useQueryClient();
  const { switchOrg } = useOrgTeamSwitcher();
  const { mutateAsync: createOrganization, isPending } =
    usePostV2CreateOrganization();

  const resetForm = React.useCallback(() => {
    setName("");
    setSlug("");
    setDescription("");
    setIsSlugEdited(false);
    setHasSubmitted(false);
    setSubmitError(null);
  }, []);

  React.useEffect(() => {
    if (open) {
      resetForm();
    }
  }, [open, resetForm]);

  const trimmedName = name.trim();
  const trimmedSlug = slug.trim();

  const nameError =
    hasSubmitted && trimmedName.length === 0 ? "Name is required" : undefined;

  const slugError =
    hasSubmitted && trimmedSlug.length === 0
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
    if (submitError) setSubmitError(null);
  }

  function handleSlugChange(event: React.ChangeEvent<HTMLInputElement>) {
    const nextSlug = event.target.value;
    setSlug(nextSlug);
    setIsSlugEdited(nextSlug.length > 0);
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
      const { orgs: currentOrgs, setOrgs } = useOrgTeamStore.getState();
      setOrgs([...currentOrgs.filter((org) => org.id !== newOrg.id), newOrg]);
      switchOrg(newOrg.id);

      void queryClient.invalidateQueries({
        queryKey: getGetV2ListUserOrganizationsQueryKey(),
      });
      void getV2ListUserOrganizations()
        .then((listResponse) => {
          if (
            listResponse.status === 200 &&
            listResponse.data.some((org) => org.id === newOrg.id)
          ) {
            useOrgTeamStore.getState().setOrgs(listResponse.data);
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

  return (
    <Dialog
      title="Create organization"
      variant="compact"
      autoFocus
      styling={{ maxWidth: "30rem" }}
      controlled={{ isOpen: open, set: handleOpenChange }}
    >
      <Dialog.Content>
        <form
          onSubmit={handleSubmit}
          className="flex flex-col gap-4"
          noValidate
        >
          <Input
            id="create-org-name"
            label="Name"
            placeholder="Acme Corp"
            value={name}
            onChange={handleNameChange}
            error={nameError}
            disabled={isPending}
            maxLength={100}
            autoFocus
            wrapperClassName="!mb-0"
          />

          <Input
            id="create-org-slug"
            label="Slug"
            placeholder="acme-corp"
            hint="Lowercase letters, numbers, and hyphens"
            value={slug}
            onChange={handleSlugChange}
            error={slugError}
            disabled={isPending}
            maxLength={100}
            wrapperClassName="!mb-0"
          />

          <Input
            id="create-org-description"
            type="textarea"
            label="Description (optional)"
            placeholder="What is this organization for?"
            value={description}
            onChange={(event) => {
              setDescription(event.target.value);
              if (submitError) setSubmitError(null);
            }}
            disabled={isPending}
            maxLength={2000}
            rows={3}
            wrapperClassName="!mb-0"
          />

          {submitError ? (
            <Text variant="small" tone="error" role="alert">
              {submitError}
            </Text>
          ) : null}

          <Dialog.Footer>
            <Button
              type="button"
              size="small"
              variant="secondary"
              disabled={isPending}
              onClick={() => handleOpenChange(false)}
            >
              Cancel
            </Button>
            <Button
              type="submit"
              size="small"
              variant="primary"
              loading={isPending}
              disabled={
                isPending ||
                trimmedName.length === 0 ||
                !ORG_SLUG_PATTERN.test(trimmedSlug)
              }
              data-testid="create-organization-submit"
            >
              Create organization
            </Button>
          </Dialog.Footer>
        </form>
      </Dialog.Content>
    </Dialog>
  );
}
