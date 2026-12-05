"use client";

import { Button } from "@/components/atoms/Button/Button";
import { Input } from "@/components/atoms/Input/Input";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import * as React from "react";
import {
  ORG_SLUG_PATTERN,
  slugifyOrgName,
  useCreateOrganizationForm,
} from "./useCreateOrganizationForm";

export { ORG_SLUG_PATTERN, slugifyOrgName };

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
  getFallbackOpener?: () => HTMLElement | null;
}

export function CreateOrganizationDialog({
  open,
  onOpenChange,
  getFallbackOpener,
}: Props) {
  const {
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
  } = useCreateOrganizationForm({ open, onOpenChange });

  return (
    <Dialog
      title="Create organization"
      variant="compact"
      styling={{ maxWidth: "30rem" }}
      getFallbackOpener={getFallbackOpener}
      controlled={{ isOpen: open, set: handleOpenChange }}
    >
      <Dialog.Content>
        <form
          onSubmit={handleSubmit}
          className="flex flex-col gap-4"
          noValidate
        >
          <div className="flex flex-col gap-1.5">
            <Input
              id="create-org-name"
              label="Name"
              placeholder="Acme Corp"
              value={name}
              onChange={handleNameChange}
              error={Boolean(nameError)}
              disabled={isPending}
              maxLength={100}
              autoFocus
              aria-invalid={Boolean(nameError)}
              aria-describedby={nameError ? "create-org-name-error" : undefined}
              wrapperClassName="!mb-0"
            />
            {nameError ? (
              <Text
                id="create-org-name-error"
                variant="small"
                weight="medium"
                tone="error"
              >
                {nameError}
              </Text>
            ) : null}
          </div>

          <div className="flex flex-col gap-1.5">
            <Input
              id="create-org-slug"
              label="Slug"
              placeholder="acme-corp"
              hint="Lowercase letters, numbers, and hyphens"
              value={slug}
              onChange={handleSlugChange}
              error={Boolean(slugError)}
              disabled={isPending}
              maxLength={100}
              spellCheck={false}
              autoComplete="off"
              aria-invalid={Boolean(slugError)}
              aria-describedby={slugError ? "create-org-slug-error" : undefined}
              wrapperClassName="!mb-0"
            />
            {slugError ? (
              <Text
                id="create-org-slug-error"
                variant="small"
                weight="medium"
                tone="error"
              >
                {slugError}
              </Text>
            ) : null}
          </div>

          <Input
            id="create-org-description"
            type="textarea"
            label="Description (optional)"
            placeholder="What is this organization for?"
            value={description}
            onChange={handleDescriptionChange}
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
              disabled={!canSubmit}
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
