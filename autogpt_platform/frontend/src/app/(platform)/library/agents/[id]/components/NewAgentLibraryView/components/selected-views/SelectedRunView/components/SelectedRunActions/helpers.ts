import type { GraphExecution } from "@/app/api/__generated__/models/graphExecution";
import { ApiError } from "@/lib/autogpt-server-api/helpers";
import {
  type DeletedKey,
  isPlatformKey,
  type SavedKey,
  type StoredKeys,
  toDeletedKey,
} from "../../../shared/deleted-keys";

export const RERUN_FORM_TITLE = "Rerun task";

// How the server refuses a key it doesn't hold for the user
export const UNKNOWN_KEY_PREFIX = "Unknown credentials #";

type RunCredential = NonNullable<StoredKeys>[string];

/** The run form a rerun opens when it can't run on the run's keys. */
export interface RerunForm {
  /** The run it reruns. */
  runId: string;
  deletedKeys: DeletedKey[];
  inputs: Record<string, unknown>;
  credentials: Record<string, RunCredential>;
  /** The deleted keys' fields, left for the user to pick a key for, each
   *  with the provider of the key it had. */
  fieldsToPick: Record<string, string>;
}

/**
 * The run's own keys the server refused as unknown: deleted since the page
 * read them. None count without the user's saved keys, as they alone mark
 * which ids are the platform's.
 */
export function getRefusedKeys(
  error: unknown,
  credentials: StoredKeys,
  savedKeys: SavedKey[] | null,
): DeletedKey[] {
  if (!savedKeys) return [];
  const unknownIDs = getUnknownKeyIDs(error);
  return Object.entries(credentials ?? {}).flatMap(([field, credential]) =>
    credential?.id &&
    unknownIDs.has(credential.id) &&
    !isPlatformKey(credential, savedKeys)
      ? [toDeletedKey(field, credential)]
      : [],
  );
}

/** Whether the server refused any of the run's keys as unknown. */
export function refusesRunKeys(error: unknown, credentials: StoredKeys) {
  const unknownIDs = getUnknownKeyIDs(error);
  return Object.values(credentials ?? {}).some(
    (credential) => credential?.id && unknownIDs.has(credential.id),
  );
}

/** The run's inputs and its keys that still exist; the deleted ones are left to pick. */
export function getRerunForm(
  run: Pick<GraphExecution, "id" | "inputs" | "credential_inputs">,
  deletedKeys: DeletedKey[],
): RerunForm {
  const deletedFields = new Set(deletedKeys.map(({ field }) => field));
  const runCredentials = Object.entries(run.credential_inputs ?? {});
  return {
    runId: run.id,
    deletedKeys,
    inputs: run.inputs ?? {},
    credentials: Object.fromEntries(
      runCredentials.filter(([field]) => !deletedFields.has(field)),
    ),
    fieldsToPick: Object.fromEntries(
      runCredentials.flatMap(([field, credential]) =>
        deletedFields.has(field) && credential
          ? [[field, credential.provider]]
          : [],
      ),
    ),
  };
}

/** Names the deleted keys, as a sentence. */
export function describeDeletedKeys(deletedKeys: DeletedKey[]) {
  const names = getNames(deletedKeys);
  const list = new Intl.ListFormat("en", { type: "conjunction" }).format(names);
  return names.length === 1
    ? `A key this task used was deleted: ${list}.`
    : `Keys this task used were deleted: ${list}.`;
}

/** What the rerun form says above the task's inputs. */
export function getRerunFormNotice(deletedKeys: DeletedKey[]) {
  const pick =
    getNames(deletedKeys).length === 1
      ? "Choose another key below to run it again."
      : "Choose other keys below to run it again.";
  return `${describeDeletedKeys(deletedKeys)} ${pick}`;
}

/** What shows in place of the rerun form when the task's version can't be read. */
export function getRunVersionErrorNotice(version: number) {
  return `This task ran version ${version} of the workflow, which couldn't be loaded. Try again, or run the current version with New workflow task.`;
}

function getNames(deletedKeys: DeletedKey[]) {
  return [...new Set(deletedKeys.map(({ name }) => name))];
}

// The ids of the keys the server refused as unknown
function getUnknownKeyIDs(error: unknown) {
  return new Set(
    getNodeErrorMessages(error)
      .filter((message) => message.startsWith(UNKNOWN_KEY_PREFIX))
      .map((message) => message.slice(UNKNOWN_KEY_PREFIX.length).trim()),
  );
}

function getNodeErrorMessages(error: unknown): string[] {
  if (!(error instanceof ApiError) || !error.isGraphValidationError()) {
    return [];
  }
  return Object.values(error.response.detail.node_errors).flatMap((fields) =>
    fields && typeof fields === "object"
      ? Object.values(fields).map(String)
      : [],
  );
}
