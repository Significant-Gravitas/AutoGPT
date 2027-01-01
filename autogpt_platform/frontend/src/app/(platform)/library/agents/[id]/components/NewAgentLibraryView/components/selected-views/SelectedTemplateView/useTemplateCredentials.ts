"use client";

import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import type { LibraryAgentPreset } from "@/app/api/__generated__/models/libraryAgentPreset";
import { CredentialsProvidersContext } from "@/providers/agent-credentials/credentials-provider";
import { useContext, useState } from "react";
import { useSavedNodeCredentials } from "../../modals/RunAgentModal/useSavedNodeCredentials";
import {
  type CredentialDraft,
  fallbackProviderFor,
  getTemplateCredentials,
  getTemplateFields,
} from "./helpers";

type Args = {
  template?: LibraryAgentPreset;
  versionAgent?: LibraryAgent;
};

/** The template's credentials draft, reconciled with the stored keys, the
 * keys saved on the workflow's steps and the user's own connections. */
export function useTemplateCredentials({ template, versionAgent }: Args) {
  const [credentialDraft, setCredentialDraft] = useState<CredentialDraft>({});
  // Stored keys the picker reported as deleted, by field. They stay in the
  // draft for the server's removed-key validation, but the picker shows the
  // field as empty so it asks for a replacement.
  const [removedKeyIDs, setRemovedKeyIDs] = useState<Record<string, string>>(
    {},
  );
  const providers = useContext(CredentialsProvidersContext);
  const templateFields = getTemplateFields(
    versionAgent?.credentials_input_schema,
    credentialDraft,
  );
  const { fields, required, awaitingStepKeys } = templateFields;
  // An explicit choice wins, but retry and restoring the step assignments
  // must remain available after choosing a provider during a lookup.
  const needsStepLookup = templateFields.requiredChoices.some(
    (key) => !template?.credentials?.[key] && !fields[key].default,
  );
  const {
    nodeCredentials,
    stepInputs,
    hasNodeCredentialsError,
    retryNodeCredentials,
    isRetryingNodeCredentials,
    isLoadingNodeCredentials,
  } = useSavedNodeCredentials(versionAgent, !!template && needsStepLookup);

  const reconciled = getTemplateCredentials({
    ...templateFields,
    draft: credentialDraft,
    stored: template?.credentials,
    nodeCredentials,
    stepInputs,
    providers,
  });
  const { displayedCredentials, usesStepKeys, incompleteFields } = reconciled;

  function providerFor(key: string) {
    return fallbackProviderFor(
      credentialDraft[key],
      fields[key],
      providers,
      usesStepKeys.has(key) ||
        incompleteFields.has(key) ||
        (awaitingStepKeys.includes(key) &&
          (isLoadingNodeCredentials || hasNodeCredentialsError)),
    );
  }

  function setCredentialValue(key: string, value?: CredentialDraft[string]) {
    setCredentialDraft((prev) => ({ ...prev, [key]: value }));
  }

  function handlePickerChange(key: string, value?: CredentialDraft[string]) {
    const stored = template?.credentials?.[key];
    // A deleted preset key is reported by the picker, not cleared by the
    // user. Keep it for the server's removed-key validation on simple fields.
    if (
      !value &&
      stored &&
      required.includes(key) &&
      !templateFields.requiredChoices.includes(key) &&
      displayedCredentials[key]?.id === stored.id &&
      !providers?.[stored.provider]?.savedCredentials.some(
        (credential) => credential.id === stored.id,
      )
    ) {
      setRemovedKeyIDs((prev) =>
        prev[key] === stored.id ? prev : { ...prev, [key]: stored.id },
      );
      return;
    }
    setCredentialValue(key, value);
  }

  function restoreStepKeys(key: string) {
    setCredentialDraft((prev) => {
      const next = { ...prev };
      delete next[key];
      return next;
    });
  }

  return {
    ...reconciled,
    credentialDraft,
    setCredentialDraft,
    requiredCredentials: required,
    awaitingStepKeys,
    hasNodeCredentialsError,
    retryNodeCredentials,
    isRetryingNodeCredentials,
    isLoadingNodeCredentials,
    fallbackProviderFor: providerFor,
    shownCredentials: hideRemovedKeys(displayedCredentials, removedKeyIDs),
    setCredentialValue,
    handlePickerChange,
    restoreStepKeys,
  };
}

function hideRemovedKeys<T extends { id?: string } | undefined>(
  credentials: Record<string, T>,
  removedKeyIDs: Record<string, string>,
): Record<string, T | undefined> {
  const shown: Record<string, T | undefined> = { ...credentials };
  for (const [key, id] of Object.entries(removedKeyIDs)) {
    if (shown[key]?.id === id) shown[key] = undefined;
  }
  return shown;
}
