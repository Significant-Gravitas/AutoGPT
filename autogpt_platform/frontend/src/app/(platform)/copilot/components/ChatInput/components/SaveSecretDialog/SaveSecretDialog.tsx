"use client";

import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Input } from "@/components/atoms/Input/Input";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { IntegrationLogo } from "@/components/molecules/IntegrationLogo/IntegrationLogo";
import { HIDDEN_FROM_REPLAY } from "@/lib/replay-privacy";
import type { SaveableSecret } from "@/lib/secret-detection";
import type { FormEvent } from "react";

import { maskSecret, whereSavedText } from "./helpers";
import { useSaveSecretDialog } from "./useSaveSecretDialog";

interface Props {
  secret: SaveableSecret;
  /** Who the message goes to: Otto, or the expert the chat is with. */
  assistantName: string;
  /** Set in an expert's chat: the connection is shared with that expert. */
  expertId?: string | null;
  expertName?: string | null;
  onCancel: () => void;
  onSaved: (credential: CredentialsMetaResponse) => void;
}

/** Saves a key found in the draft as a connection, as Settings ›
 *  Integrations would, so the message can name the connection instead. */
export function SaveSecretDialog({
  secret,
  assistantName,
  expertId,
  expertName,
  onCancel,
  onSaved,
}: Props) {
  const dialog = useSaveSecretDialog({
    secret,
    expertId,
    expertName,
    onSaved,
  });

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    // The composer renders this inside its own form, and React carries a
    // submit up through the portal to it, which would send the message.
    event.stopPropagation();
    void dialog.save();
  }

  return (
    <Dialog
      title="Save as a connection"
      styling={{ maxWidth: "28rem" }}
      controlled={{
        isOpen: true,
        set: (open) => {
          if (!open && !dialog.isSaving) onCancel();
        },
      }}
    >
      <Dialog.Content>
        <form onSubmit={handleSubmit} className="flex flex-col gap-4">
          <Text variant="body" tone="secondary">
            {whereSavedText({
              noun: secret.noun,
              assistantName,
              sharedWith: expertId ? (expertName ?? assistantName) : null,
            })}
          </Text>
          <dl className="flex flex-col gap-2">
            <div className="flex items-center justify-between gap-3">
              <Text variant="body" as="dt" tone="secondary">
                Service
              </Text>
              <dd className="flex items-center gap-2">
                <IntegrationLogo provider={secret.provider} alt="" />
                <Text variant="body" as="span" weight="medium" tone="primary">
                  {secret.service}
                </Text>
              </dd>
            </div>
            <div className="flex items-center justify-between gap-3">
              <Text variant="body" as="dt" tone="secondary">
                {secret.noun === "key" ? "Key" : "Token"}
              </Text>
              <Text
                variant="body"
                as="dd"
                mono
                tone="primary"
                className={HIDDEN_FROM_REPLAY}
              >
                {maskSecret(secret.value)}
              </Text>
            </div>
          </dl>
          <Input
            id="save-secret-name"
            label="Name"
            labelVariant="small"
            size="small"
            autoComplete="off"
            value={dialog.name}
            onChange={(event) => dialog.setName(event.target.value)}
            wrapperClassName="!mb-0"
          />
          <Dialog.Footer>
            <Button
              type="button"
              variant="secondary"
              size="small"
              disabled={dialog.isSaving}
              onClick={onCancel}
            >
              Cancel
            </Button>
            <Button
              type="submit"
              variant="primary"
              size="small"
              disabled={!dialog.canSave}
              loading={dialog.isSaving}
            >
              Save connection
            </Button>
          </Dialog.Footer>
        </form>
      </Dialog.Content>
    </Dialog>
  );
}
