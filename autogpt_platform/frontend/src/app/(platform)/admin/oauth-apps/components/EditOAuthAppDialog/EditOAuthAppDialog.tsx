"use client";

import type { AdminOAuthApp } from "@/app/api/__generated__/models/adminOAuthApp";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { Form } from "@/components/molecules/Form/Form";

import { FormError } from "../OAuthAppFields/FormError";
import {
  OAuthAppAccessFields,
  OAuthAppNameFields,
} from "../OAuthAppFields/OAuthAppFields";
import { useEditOAuthAppForm } from "./useEditOAuthAppForm";

interface Props {
  app: AdminOAuthApp;
  onClose: () => void;
}

export function EditOAuthAppDialog({ app, onClose }: Props) {
  const { form, isPending, handleSubmit } = useEditOAuthAppForm({
    app,
    onClose,
  });

  return (
    <Dialog
      title={`Edit ${app.name}`}
      styling={{ maxWidth: "38rem" }}
      controlled={{
        isOpen: true,
        set: (next) => {
          if (!next && !isPending) onClose();
        },
      }}
    >
      <Dialog.Content>
        <Form form={form} onSubmit={handleSubmit} spacing="stack" focusInset>
          <Text variant="small" tone="secondary">
            Client ID{" "}
            <Text as="span" variant="small" mono>
              {app.client_id}
            </Text>
            . The client ID and whether the app is public can&apos;t be changed.
          </Text>
          <OAuthAppNameFields />
          <OAuthAppAccessFields />
          <Text variant="small" tone="secondary">
            Taking a scope away signs out everyone who was granted it through
            this app.
          </Text>
          <FormError message={form.formState.errors.root?.server?.message} />
          <div className="flex justify-end gap-2">
            <Button
              type="button"
              variant="secondary"
              disabled={isPending}
              onClick={onClose}
            >
              Cancel
            </Button>
            <Button
              type="submit"
              variant="primary"
              disabled={!form.formState.isValid || isPending}
              loading={isPending}
            >
              Save changes
            </Button>
          </div>
        </Form>
      </Dialog.Content>
    </Dialog>
  );
}
