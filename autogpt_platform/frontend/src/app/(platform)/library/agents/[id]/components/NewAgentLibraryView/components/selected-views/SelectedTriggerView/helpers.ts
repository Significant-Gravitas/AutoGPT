import type { LibraryAgentPreset } from "@/app/api/__generated__/models/libraryAgentPreset";
import type { CredentialsProvidersContextType } from "@/providers/agent-credentials/credentials-provider";
import { getDeletedKeys, type StoredKeys } from "../shared/deleted-keys";

// Mirrors the backend's `node_input_mask_key()`: a triggered preset nests the
// trigger block's config under a per-node key, alongside its regular graph
// inputs. The node id isn't exposed to the client, so the key is found as the
// backend's `stored_trigger_mask_key` finds it, by prefix and an object value
// (a graph has at most one trigger node), and preserved on save rather than
// reconstructed.
const NODE_INPUT_MASK_PREFIX = "_node_input_mask_";

export type SplitPresetInputs = {
  inputs: Record<string, unknown>;
  triggerConfig: Record<string, unknown>;
  maskKey: string | null;
};

// The backend reads an attached preset with no mask key, one the boot backfill
// has not nested yet, as all trigger config, and nests it when it is saved.
export function splitTriggerPresetInputs(
  presetInputs: Record<string, unknown> | null | undefined,
): SplitPresetInputs {
  const split = splitPresetInputs(presetInputs);
  if (split.maskKey) return split;
  return { inputs: {}, triggerConfig: split.inputs, maskKey: null };
}

export function mergeTriggerPresetInputs(
  split: SplitPresetInputs,
): Record<string, unknown> {
  return split.maskKey ? mergePresetInputs(split) : { ...split.triggerConfig };
}

export function splitPresetInputs(
  presetInputs: Record<string, unknown> | null | undefined,
): SplitPresetInputs {
  const all = presetInputs ?? {};
  const maskKey =
    Object.keys(all).find((key) => isTriggerMask(key, all[key])) ?? null;

  if (!maskKey) return { inputs: { ...all }, triggerConfig: {}, maskKey: null };

  const { [maskKey]: mask, ...inputs } = all;
  return { inputs, triggerConfig: mask as Record<string, unknown>, maskKey };
}

export function mergePresetInputs({
  inputs,
  triggerConfig,
  maskKey,
}: SplitPresetInputs): Record<string, unknown> {
  if (!maskKey) return { ...inputs };
  return { ...inputs, [maskKey]: triggerConfig };
}

/**
 * Whether the login a trigger's webhook was registered with is gone; null while
 * the person's logins are loading.
 */
export function hasLostLogin(args: {
  preset: LibraryAgentPreset;
  loginField: string | null | undefined;
  allProviders: CredentialsProvidersContextType | null;
}): boolean | null {
  if (!args.loginField) return false;
  const login = splitPresetInputs(args.preset.inputs).triggerConfig[
    args.loginField
  ] as NonNullable<StoredKeys>[string] | undefined;
  if (!login) return false;
  if (!args.allProviders) return null;
  return getDeletedKeys({ login }, args.allProviders).length > 0;
}

/**
 * Whether the form's logins are others than a stopped trigger's stored ones. A
 * field its picker emptied because the login is gone is no change: sent along, it
 * would have a new name refused.
 */
export function hasPickedLogins(args: {
  stored: StoredKeys;
  form: Record<string, NonNullable<StoredKeys>[string] | undefined>;
  allProviders: CredentialsProvidersContextType | null;
}): boolean {
  const form = { ...args.form };
  for (const { field } of getDeletedKeys(args.stored, args.allProviders)) {
    form[field] ??= args.stored?.[field];
  }
  return JSON.stringify(form) !== JSON.stringify(args.stored ?? {});
}

// A graph input may use the prefix too; only an object under it is the config.
function isTriggerMask(key: string, value: unknown) {
  return (
    key.startsWith(NODE_INPUT_MASK_PREFIX) &&
    typeof value === "object" &&
    value !== null &&
    !Array.isArray(value)
  );
}
