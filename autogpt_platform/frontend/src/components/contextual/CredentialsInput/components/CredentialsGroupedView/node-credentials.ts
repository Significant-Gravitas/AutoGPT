import {
  CredentialsMetaInput,
  CredentialsMetaResponse,
} from "@/lib/autogpt-server-api/types";
import { CredentialsProvidersContextType } from "@/providers/agent-credentials/credentials-provider";
import { isSystemCredential } from "../../helpers";
import { hasRequiredScopes, matchesDiscriminatorValues } from "./helpers";

export interface CredentialFieldSchema {
  credentials_provider?: string[];
  credentials_types?: string[];
  credentials_scopes?: string[];
  discriminator_values?: string[];
  /** A step under the field refuses the platform's keys, so it takes the user's own. */
  refuses_platform_credentials?: boolean;
}

interface GraphSteps {
  nodes?: Array<{ id?: string; input_default?: Record<string, unknown> }>;
}

type StepRequirements = Pick<
  CredentialFieldSchema,
  "credentials_scopes" | "refuses_platform_credentials"
>;

interface CredentialBinding extends StepRequirements {
  node_id: string;
  field_name: string;
  required: boolean;
}

interface StepInput extends StepRequirements {
  required: boolean;
  credential?: CredentialsMetaInput;
}

export type StepInputs = Map<string, StepInput[]>;

/** A field can span sub-workflows and several inputs on the same step. */
export function getBoundStepInputs(
  graphs: GraphSteps[],
  schema?: Record<string, unknown>,
): StepInputs {
  const fields = schema?.properties as
    | Record<string, { credential_bindings?: CredentialBinding[] }>
    | undefined;
  const inputs = new Map(
    graphs.flatMap((graph) =>
      (graph.nodes ?? []).map((node) => [node.id, node.input_default] as const),
    ),
  );
  const result: StepInputs = new Map();
  for (const [key, field] of Object.entries(fields ?? {})) {
    if (!field.credential_bindings?.length) continue;
    result.set(
      key,
      field.credential_bindings.map((binding) => {
        const value = inputs.get(binding.node_id)?.[binding.field_name];
        return {
          required: binding.required,
          credentials_scopes: binding.credentials_scopes,
          refuses_platform_credentials: binding.refuses_platform_credentials,
          credential: isCredentialsMetaInput(value) ? value : undefined,
        };
      }),
    );
  }
  return result;
}

interface UserChoiceArgs {
  schema: CredentialFieldSchema;
  /** Whether the run needs the field filled. */
  isRequired: boolean;
  /** The steps' keys couldn't be read, so which key they use is unknown. */
  nodeCredentialsUnknown?: boolean;
  allProviders: CredentialsProvidersContextType | null;
}

interface StartingCredentialArgs extends UserChoiceArgs {
  nodeCredentials: CredentialsMetaInput[];
  /** The key the field starts on when the steps don't decide, e.g. the platform's. */
  findFallbackCredential: () => CredentialsMetaInput | undefined;
}

/** The credentials picked on a workflow's steps, read from each step's saved inputs. */
export function getSavedNodeCredentials(
  nodeInputs: Array<Record<string, unknown> | null | undefined>,
): CredentialsMetaInput[] {
  return nodeInputs.flatMap((inputs) =>
    Object.values(inputs ?? {}).filter(isCredentialsMetaInput),
  );
}

/** The inputs saved on these graphs' steps, e.g. a workflow's and its sub-workflows'. */
export function getStepInputs(graphs: GraphSteps[]) {
  return graphs.flatMap((graph) =>
    (graph.nodes ?? []).map((node) => node.input_default),
  );
}

/** Tells two sets of step keys apart, whatever order the steps come in. */
export function getNodeCredentialsKey(nodeCredentials: CredentialsMetaInput[]) {
  return nodeCredentials
    .map((credential) => `${credential.provider}/${credential.id}`)
    .sort()
    .join(",");
}

/**
 * The key a run field starts on: the user's own key the workflow's steps
 * agree on, else the field's fallback. While the steps' keys are unknown, a
 * required field the user has a key of their own for starts on none, so the
 * platform's key can't silently replace a step's: the user picks.
 */
export function getStartingCredential({
  schema,
  isRequired,
  nodeCredentials,
  nodeCredentialsUnknown = false,
  allProviders,
  findFallbackCredential,
}: StartingCredentialArgs) {
  const nodeCredential = findNodeCredential(
    schema,
    nodeCredentials,
    allProviders,
  );
  if (nodeCredential) return toCredentialsInput(nodeCredential);
  if (
    awaitsUserChoice({
      schema,
      isRequired,
      nodeCredentialsUnknown,
      allProviders,
    })
  ) {
    return undefined;
  }
  return findFallbackCredential();
}

/**
 * Whether a field's key is left for the user to pick: the steps' keys are
 * unknown, the run needs the field, and the user has a key of their own that
 * fits it. An optional field starts on the platform's key.
 */
export function awaitsUserChoice({
  schema,
  isRequired,
  nodeCredentialsUnknown = false,
  allProviders,
}: UserChoiceArgs) {
  return (
    nodeCredentialsUnknown &&
    isRequired &&
    hasOwnCredentialFor([schema], allProviders)
  );
}

/**
 * The key every step under this field was set to use. Each step's saved key
 * counts, the platform's included; a step with no key, or with a key that no
 * longer exists, doesn't. Steps set to different keys give no answer. So do
 * steps set to the platform's key on a field with one provider, which falls
 * back to that key anyway; a field open to several providers falls back to
 * the first one's, so there the platform key the steps agree on is named.
 * A field whose steps refuse the platform's keys never gets one this way.
 */
export function findNodeCredential(
  schema: CredentialFieldSchema,
  nodeCredentials: CredentialsMetaInput[],
  allProviders: CredentialsProvidersContextType | null,
) {
  const choice = getStepCredentialChoice(schema, nodeCredentials, allProviders);
  if (!choice || choice === "per-step") return undefined;
  const hasOneProvider = (schema.credentials_provider ?? []).length <= 1;
  return hasOneProvider && isSystemCredential(choice) ? undefined : choice;
}

/** Distinct step assignments must be left to the executor. */
export function getStepCredentialChoice(
  schema: CredentialFieldSchema,
  nodeCredentials: CredentialsMetaInput[],
  allProviders: CredentialsProvidersContextType | null,
) {
  const choices = new Map<string, CredentialsMetaResponse>();
  for (const nodeCredential of nodeCredentials) {
    const saved = findSavedCredential(nodeCredential, allProviders);
    if (saved && isUnderField(saved, schema)) choices.set(saved.id, saved);
  }

  if (choices.size === 0) return undefined;
  for (const choice of choices.values()) {
    if (!meetsRequirements(choice, schema)) return undefined;
  }
  if (choices.size > 1) return "per-step" as const;
  return choices.values().next().value;
}

function meetsRequirements(
  key: CredentialsMetaResponse,
  requirements: StepRequirements,
) {
  return (
    !(requirements.refuses_platform_credentials && isSystemCredential(key)) &&
    hasRequiredScopes(key, requirements.credentials_scopes)
  );
}

/** Check every receiving input before allowing a run without a shared key. */
export function getBoundStepChoice(
  field: CredentialFieldSchema,
  bindings: StepInput[],
  providers: CredentialsProvidersContextType | null,
) {
  const required = bindings.filter((input) => input.required);
  if (!required.length) return "incomplete";
  if (!bindings.some((input) => input.credential)) return undefined;
  const keys = new Map<string, CredentialsMetaResponse>();
  for (const input of bindings) {
    // An optional step may have no key, but the run checks one it has.
    if (!input.required && !input.credential) continue;
    const saved =
      input.credential && findSavedCredential(input.credential, providers);
    if (!saved || !isUnderField(saved, field)) return "incomplete";
    // Older bindings omit these constraints. Explicit false and [] mean
    // this step allows a platform key or needs no scopes, respectively.
    if (
      !meetsRequirements(saved, {
        credentials_scopes:
          input.credentials_scopes ?? field.credentials_scopes,
        refuses_platform_credentials:
          input.refuses_platform_credentials ??
          field.refuses_platform_credentials,
      })
    )
      return "incomplete";
    if (input.required) keys.set(saved.id, saved);
  }
  // A field-wide override would also fill optional inputs.
  if (keys.size > 1 || required.length < bindings.length) return "per-step";
  const shared = keys.values().next().value;
  return shared && meetsRequirements(shared, field) ? shared : "per-step";
}

/** The saved keys, the platform's included, that fit a field: provider, type, host and scopes. */
export function getFittingCredentials(
  schema: CredentialFieldSchema,
  allProviders: CredentialsProvidersContextType | null,
) {
  return (schema.credentials_provider ?? []).flatMap((providerName) =>
    (allProviders?.[providerName]?.savedCredentials ?? []).filter(
      (credential) =>
        isUnderField(credential, schema) &&
        hasRequiredScopes(credential, schema.credentials_scopes),
    ),
  );
}

/** Whether a picked credential is one of the user's own, not a platform key. */
export function isOwnCredential(
  selected: CredentialsMetaInput | undefined,
  allProviders: CredentialsProvidersContextType | null,
) {
  if (!selected?.id) return false;
  const saved = findSavedCredential(selected, allProviders);
  return saved !== undefined && !isSystemCredential(saved);
}

/** Whether the user has a key of their own that fits any of these fields. */
export function hasOwnCredentialFor(
  schemas: CredentialFieldSchema[],
  allProviders: CredentialsProvidersContextType | null,
) {
  return schemas.some(
    (schema) => findOwnCredentialProvider(schema, allProviders) !== undefined,
  );
}

/** The first of a field's providers the user has a key of their own for that
 *  fits the field, or else the first their team or organization has one for. */
export function findOwnCredentialProvider(
  schema: CredentialFieldSchema,
  allProviders: CredentialsProvidersContextType | null,
) {
  const findProvider = (isShared: boolean) =>
    (schema.credentials_provider ?? []).find((providerName) =>
      (allProviders?.[providerName]?.savedCredentials ?? []).some(
        (credential) =>
          Boolean(credential.owner_type) === isShared &&
          !isSystemCredential(credential) &&
          isUnderField(credential, schema),
      ),
    );
  return findProvider(false) ?? findProvider(true);
}

export function toCredentialsInput(
  credential: CredentialsMetaResponse,
): CredentialsMetaInput {
  return {
    id: credential.id,
    provider: credential.provider,
    type: credential.type,
    title: credential.title,
  };
}

function isCredentialsMetaInput(value: unknown): value is CredentialsMetaInput {
  if (typeof value !== "object" || value === null) return false;
  const { id, provider, type } = value as Record<string, unknown>;
  return (
    typeof id === "string" &&
    id !== "" &&
    typeof provider === "string" &&
    typeof type === "string"
  );
}

// Whether a key sits under this field, which the run fills for every step it
// covers: its provider, type and host fit. Scopes don't decide it: the field
// asks for all its steps'.
function isUnderField(
  credential: CredentialsMetaResponse,
  schema: CredentialFieldSchema,
) {
  const credentialTypes = schema.credentials_types ?? [];
  return (
    (schema.credentials_provider ?? []).includes(credential.provider) &&
    (credentialTypes.length === 0 ||
      credentialTypes.includes(credential.type)) &&
    matchesDiscriminatorValues(credential, schema.discriminator_values)
  );
}

function findSavedCredential(
  credential: CredentialsMetaInput,
  allProviders: CredentialsProvidersContextType | null,
) {
  // A step's saved inputs are workflow data: a provider name outside the
  // list, such as "constructor", must not reach an inherited property.
  if (!allProviders || !Object.hasOwn(allProviders, credential.provider))
    return undefined;
  return allProviders[credential.provider]?.savedCredentials.find(
    (saved) => saved.id === credential.id,
  );
}
