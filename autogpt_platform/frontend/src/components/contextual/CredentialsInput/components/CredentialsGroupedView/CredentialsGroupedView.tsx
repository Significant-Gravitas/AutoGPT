import { useState } from "react";
import {
  Accordion,
  AccordionContent,
  AccordionItem,
  AccordionTrigger,
} from "@/components/molecules/Accordion/Accordion";
import { CredentialsMetaInput } from "@/lib/autogpt-server-api/types";
import type { CredentialField } from "./helpers";
import { getProviderLabels } from "../RunCredentialField/helpers";
import {
  PickerField,
  useCredentialsGroupedView,
} from "./useCredentialsGroupedView";
import { RunCredentialField } from "../RunCredentialField/RunCredentialField";
import { SlidersHorizontalIcon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";

const SYSTEM_SECTION = "system-credentials";
const NO_NODE_CREDENTIALS: CredentialsMetaInput[] = [];
const NO_CLEARED_FIELDS: string[] = [];
const NO_FIELDS_TO_PICK: Record<string, string> = {};

type Props = {
  credentialFields: CredentialField[];
  requiredCredentials: Set<string>;
  inputCredentials: Record<string, CredentialsMetaInput | undefined>;
  inputValues: Record<string, any>;
  onCredentialChange: (key: string, value?: CredentialsMetaInput) => void;
  /** Called instead of onCredentialChange for a key the view picks itself. */
  onAutoSelect?: (key: string, value: CredentialsMetaInput) => void;
  /**
   * Called instead of onCredentialChange for a change a field's picker makes
   * by itself, as when it lets go of a key it can't offer.
   */
  onPickerChange?: (key: string, value?: CredentialsMetaInput) => void;
  /** The credentials picked on the workflow's steps; a field starts on the user's own key among them. */
  nodeCredentials?: CredentialsMetaInput[];
  /** The steps' keys couldn't be read: a field the user has a key of their own for is left for them to pick. */
  nodeCredentialsUnknown?: boolean;
  /** Fields the user set to none: nothing fills them again. */
  clearedFields?: string[];
  /** Fields left for the user to pick a key for, e.g. one whose key was deleted, each with the provider of the key it had: shown, and never filled for them. One open to several providers offers that provider's keys. */
  fieldsToPick?: Record<string, string>;
};

export function CredentialsGroupedView({
  credentialFields,
  requiredCredentials,
  inputCredentials,
  inputValues,
  onCredentialChange,
  onAutoSelect,
  onPickerChange,
  nodeCredentials = NO_NODE_CREDENTIALS,
  nodeCredentialsUnknown = false,
  clearedFields = NO_CLEARED_FIELDS,
  fieldsToPick = NO_FIELDS_TO_PICK,
}: Props) {
  const {
    visibleFields,
    collapsedFields,
    hasMissingSystemCredentials,
    handleFieldChange,
    handleSystemSectionChange,
  } = useCredentialsGroupedView({
    credentialFields,
    requiredCredentials,
    inputCredentials,
    onCredentialChange,
    onAutoSelect,
    nodeCredentials,
    nodeCredentialsUnknown,
    clearedFields,
    fieldsToPick,
  });

  // A picker remounts when it moves out of the collapsed section.
  const [providers, setProviders] = useState<Record<string, string>>({});
  const providerLabels = getProviderLabels(credentialFields);

  function renderField({ key, schema, pickerSchema, autoSelect }: PickerField) {
    const isOptional = !requiredCredentials.has(key);
    return (
      <RunCredentialField
        key={key}
        providerLabel={providerLabels.get(key)}
        schema={{ ...schema, discriminator: undefined }}
        fallbackProvider={
          providers[key] ?? pickerSchema?.credentials_provider[0]
        }
        onProviderChange={(provider) => {
          setProviders((current) => ({ ...current, [key]: provider }));
          if (inputCredentials?.[key]?.provider)
            handleFieldChange(key, undefined);
        }}
        selectedCredentials={inputCredentials?.[key]}
        onSelectCredentials={(value) => {
          handleFieldChange(key, value);
        }}
        onAutoSelectCredentials={
          onPickerChange && ((value) => onPickerChange(key, value))
        }
        siblingInputs={inputValues}
        isOptional={isOptional}
        autoSelect={autoSelect}
      />
    );
  }

  return (
    <div className="space-y-6">
      {visibleFields.map(renderField)}

      {collapsedFields.length > 0 && (
        <Accordion
          type="single"
          collapsible
          onValueChange={handleSystemSectionChange}
          variant="plain"
          className={visibleFields.length > 0 ? "mt-4" : ""}
        >
          <AccordionItem value={SYSTEM_SECTION}>
            <AccordionTrigger className="text-body text-foreground-tertiary">
              <div className="flex items-center gap-1">
                <Icon icon={SlidersHorizontalIcon} size={16} /> System
                credentials
                {hasMissingSystemCredentials && (
                  <span className="text-error">(missing)</span>
                )}
              </div>
            </AccordionTrigger>
            <AccordionContent>
              <div className="space-y-6 px-1 pt-2">
                {collapsedFields.map(renderField)}
              </div>
            </AccordionContent>
          </AccordionItem>
        </Accordion>
      )}
    </div>
  );
}
