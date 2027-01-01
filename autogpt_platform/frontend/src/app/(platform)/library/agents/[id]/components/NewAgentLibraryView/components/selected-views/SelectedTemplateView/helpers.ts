import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import {
  type CredentialFieldSchema,
  type StepInputs,
  findOwnCredentialProvider,
  getBoundStepChoice,
  toCredentialsInput,
} from "@/components/contextual/CredentialsInput/components/CredentialsGroupedView/node-credentials";
import {
  type BlockIOSubSchema,
  type CredentialsMetaInput,
  DataType,
  resolveDataType,
} from "@/lib/autogpt-server-api/types";
import { parseNumberInput } from "@/lib/integer-input";
import type { CredentialsProvidersContextType } from "@/providers/agent-credentials/credentials-provider";
import isEqual from "lodash/isEqual";

type InputSchema =
  | { properties?: Record<string, BlockIOSubSchema> }
  | null
  | undefined;

// A credential reload also refreshes the preset. Keep only local edits over
// the refreshed values so the next save cannot restore untouched old inputs.
// `schema` is the object schema the form shows these values with.
export function keepInputEdits(
  before: Record<string, unknown>,
  draft: Record<string, unknown>,
  refreshed: Record<string, unknown>,
  schema?: InputSchema,
) {
  return {
    ...refreshed,
    ...Object.fromEntries(
      Object.entries(draft).filter(
        ([key, value]) => !isSameInput(schema, key, value, before[key]),
      ),
    ),
  };
}

// A number field keeps its text as typed while a preset stores the number,
// so "5" retyped over a stored 5 is no edit. Only number fields are read
// this way: "05" changed to "5" in a text field is a real edit.
function isSameInput(
  schema: InputSchema,
  key: string,
  value: unknown,
  stored: unknown,
) {
  const fields = schema?.properties ?? {};
  if (
    Object.hasOwn(fields, key) &&
    resolveDataType(fields[key]).type === DataType.NUMBER
  ) {
    return isEqual(asSentNumber(value), asSentNumber(stored));
  }
  return isEqual(value, stored);
}

function asSentNumber(value: unknown) {
  return typeof value === "string" ? parseNumberInput(value) : value;
}

// An absent field may inherit a step key. A provider choice can pick its
// only key, while an explicit undefined means the user chose no key.
export type CredentialDraft = Record<
  string,
  CredentialsMetaInput | { provider: string } | undefined
>;

export function getTemplateFields(
  schema: LibraryAgent["credentials_input_schema"] | undefined,
  draft: CredentialDraft,
) {
  const fields = (schema?.properties ?? {}) as Record<
    string,
    CredentialFieldSchema & {
      default?: CredentialsMetaInput;
      credential_bindings?: unknown[];
    }
  >;
  const required = (schema?.required as string[] | undefined) ?? [];
  // A single provider can also span steps with different accounts.
  const requiredChoices = required.filter(
    (key) =>
      (fields[key]?.credentials_provider?.length ?? 0) > 1 ||
      (fields[key]?.credential_bindings?.length ?? 0) > 1,
  );
  const awaitingStepKeys = requiredChoices.filter(
    (key) => !Object.hasOwn(draft, key) && !fields[key]?.default,
  );
  return { fields, required, requiredChoices, awaitingStepKeys };
}

type Args = ReturnType<typeof getTemplateFields> & {
  draft: CredentialDraft;
  stored?: Record<string, CredentialsMetaInput>;
  nodeCredentials: CredentialsMetaInput[];
  stepInputs?: StepInputs;
  providers: CredentialsProvidersContextType | null;
};

export function fallbackProviderFor(
  choice: CredentialDraft[string],
  field: CredentialFieldSchema,
  providers: Args["providers"],
  waitForChoice: boolean,
) {
  if (choice) return choice.provider;
  // Mounting the picker can immediately select its only key.
  if (waitForChoice) return undefined;
  return field && findOwnCredentialProvider(field, providers);
}

function templateStepChoice(
  field: CredentialFieldSchema,
  bindings: ReturnType<StepInputs["get"]>,
  providers: Args["providers"],
  nodeCredentials: CredentialsMetaInput[],
) {
  // Older graph responses don't identify which steps belong to this field.
  // Never infer a shared override from a flat list of saved keys.
  if (!bindings) return nodeCredentials.length ? "incomplete" : undefined;
  return getBoundStepChoice(field, bindings, providers);
}

export function getTemplateCredentials({
  draft,
  stored,
  fields,
  required,
  requiredChoices,
  awaitingStepKeys,
  nodeCredentials,
  stepInputs,
  providers,
}: Args) {
  const credentials: Record<string, CredentialsMetaInput> = {};
  const unfilled: Record<string, undefined> = {};
  const clearedFields = new Set<string>();
  // A provider picked without a key yet: that choice would otherwise be
  // dropped from the run, even on an optional field.
  const pendingProviderFields = new Set<string>();
  for (const [key, value] of Object.entries(draft)) {
    if (value && "id" in value) {
      credentials[key] = value;
    } else {
      unfilled[key] = undefined;
      if (value === undefined) clearedFields.add(key);
      else pendingProviderFields.add(key);
    }
  }

  // Display and run with a shared step key without saving it to the preset.
  const runCredentials = { ...credentials };
  const usesStepKeys = new Set<string>();
  const restorableStepKeys = new Set<string>();
  const incompleteFields = new Set<string>();
  for (const key of requiredChoices) {
    if (stored?.[key] || fields[key].default) continue;
    const saved = templateStepChoice(
      fields[key],
      stepInputs?.get(key),
      providers,
      nodeCredentials,
    );
    if (!awaitingStepKeys.includes(key)) {
      if (saved === "per-step") restorableStepKeys.add(key);
      continue;
    }
    // An override would replace every step's key.
    if (saved === "per-step") usesStepKeys.add(key);
    else if (saved === "incomplete") incompleteFields.add(key);
    else if (saved) runCredentials[key] = toCredentialsInput(saved);
  }

  // Execution merges overrides into the stored preset. Omitting a cleared
  // optional key would silently reuse it until the clear is saved.
  const emptyOptionalFields = Object.keys(unfilled).filter(
    (key) => !required.includes(key),
  );
  const needsCredentialSave = emptyOptionalFields.some(
    (key) => !!stored?.[key],
  );
  // The server must also reject an override added after a clear was saved.
  const fieldsWithoutOverride = [...usesStepKeys, ...emptyOptionalFields];
  const displayedCredentials = { ...runCredentials, ...unfilled };
  const canStart =
    !needsCredentialSave &&
    pendingProviderFields.size === 0 &&
    !required.some((key) => Object.hasOwn(unfilled, key)) &&
    requiredChoices.every((key) => {
      if (usesStepKeys.has(key)) return true;
      const field = fields[key];
      const value = Object.hasOwn(displayedCredentials, key)
        ? displayedCredentials[key]
        : field.default;
      return (
        !!value?.id && field.credentials_provider?.includes(value.provider)
      );
    });

  return {
    credentials,
    runCredentials,
    displayedCredentials,
    clearedFields,
    usesStepKeys,
    restorableStepKeys,
    fieldsWithoutOverride,
    incompleteFields,
    needsCredentialSave,
    canStart,
  };
}
