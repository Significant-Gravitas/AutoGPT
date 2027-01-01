import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import type { GraphExecutionJobInfo } from "@/app/api/__generated__/models/graphExecutionJobInfo";
import type { RunPlace } from "@/components/contextual/CredentialsInput/run-place/helpers";
import type { CredentialsProvidersContextType } from "@/providers/agent-credentials/credentials-provider";
import {
  checkDeletedKeys,
  getDeletedKeys,
  getSavedKeys,
  readSavedKeys,
} from "../../../shared/deleted-keys";

/**
 * The schedule's keys that are gone. The page read the user's keys when it
 * loaded, so one saved since, in another tab, isn't among them: the keys are
 * read again first, and the ones the page doesn't list come back to join it.
 */
export async function findDeletedKeys(
  schedule: GraphExecutionJobInfo,
  allProviders: CredentialsProvidersContextType,
  place: RunPlace | null = null,
) {
  const credentials = schedule.input_credentials ?? null;
  const missing = getDeletedKeys(credentials, allProviders);
  if (missing.length === 0) {
    return { deletedKeys: missing, unlistedKeys: [], keysUnread: false };
  }
  const saved = await readSavedKeys(
    getTenantRequestInit(
      schedule.organization_id ?? null,
      schedule.team_id ?? null,
    ),
    place,
  );
  // Unread, a key the page doesn't list may still exist: the form keeps every
  // key and lets none change, rather than call one deleted
  if (!saved) return { deletedKeys: [], unlistedKeys: [], keysUnread: true };
  const listed = new Set(getSavedKeys(allProviders)?.map(({ id }) => id));
  return {
    deletedKeys: checkDeletedKeys(missing, credentials, saved),
    // The team's and the organization's come back to the page by themselves.
    unlistedKeys: saved.flatMap((key) =>
      listed.has(key.id) || "owner_type" in key ? [] : [key],
    ),
    keysUnread: false,
  };
}
