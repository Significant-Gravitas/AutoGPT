import { getV1OnboardingState } from "@/app/api/__generated__/endpoints/onboarding/onboarding";
import type { OnboardingWizardProgress } from "@/app/api/__generated__/models/onboardingWizardProgress";
import type { UserOnboarding } from "@/app/api/__generated__/models/userOnboarding";
import {
  clearLocalProgress,
  readLocalProgress,
  readProgress,
  sameProgress,
  writeLocalProgress,
} from "./progress";

type LoadedWizardProgress =
  | { kind: "complete" | "accountChanged" | "conflict" | "unavailable" }
  | {
      kind: "ready";
      progress: OnboardingWizardProgress | null;
      revision: number;
      offline: boolean;
      needsSync: boolean;
    };

/** The onboarding state the server read for a page's first render. */
export interface ServerRead {
  userID: string;
  readAt: number;
  state: UserOnboarding;
}

// Server reads already handed to a load in this page's lifetime. A read
// stands in for one load only: a retry asks the server again, and so does a
// wizard that mounts again from a payload Next kept (a back navigation),
// whose read is older than what this tab may have saved since.
const takenServerReads = new Set<string>();

export function takeServerRead(read: ServerRead | null, userID: string) {
  if (read?.userID !== userID) return undefined;
  const key = `${read.userID}:${read.readAt}`;
  if (takenServerReads.has(key)) return undefined;
  takenServerReads.add(key);
  return read.state;
}

// *serverRead* is the account's onboarding state as the server read it for
// this page's first render; with it the browser doesn't ask again, unless
// this device already holds a later revision (another tab saved since).
export async function loadWizardProgress(
  userID: string,
  reloadLatest: boolean,
  abort: AbortController,
  serverRead?: UserOnboarding,
): Promise<LoadedWizardProgress> {
  const cached = readLocalProgress(userID);
  const local = reloadLatest ? null : cached;
  try {
    const isServerReadCurrent =
      !!serverRead &&
      (cached?.revision ?? 0) <= (serverRead.wizardRevision ?? 0);
    const result = isServerReadCurrent
      ? { status: 200 as const, data: serverRead }
      : await readOnboardingState(abort);
    if (result.status !== 200) throw new Error("Could not load onboarding.");
    if (result.data.userId !== userID) return { kind: "accountChanged" };
    if (result.data.completedSteps.includes("ONBOARDING_COMPLETE"))
      return { kind: "complete" };
    const revision = result.data.wizardRevision ?? 0;
    const serverProgress = readProgress(result.data.wizardProgress);
    if (
      local?.pending &&
      local.revision !== revision &&
      !sameProgress(local.progress, serverProgress)
    ) {
      return { kind: "conflict" };
    }
    const needsSync =
      !!local?.pending && !sameProgress(local.progress, serverProgress);
    if (!needsSync && !abort.signal.aborted)
      cacheConfirmedProgress(userID, serverProgress, revision, cached);
    return {
      kind: "ready",
      progress: local?.pending ? local.progress : serverProgress,
      revision,
      offline: false,
      needsSync,
    };
  } catch {
    return local
      ? {
          kind: "ready",
          progress: local.progress,
          revision: local.revision,
          offline: true,
          needsSync: local.pending,
        }
      : { kind: "unavailable" };
  }
}

async function readOnboardingState(abort: AbortController) {
  const timeout = setTimeout(() => abort.abort(), 10_000);
  try {
    return await getV1OnboardingState({ signal: abort.signal });
  } finally {
    clearTimeout(timeout);
  }
}

function cacheConfirmedProgress(
  userID: string,
  progress: OnboardingWizardProgress | null,
  revision: number,
  cached: ReturnType<typeof readLocalProgress>,
) {
  const current = readLocalProgress(userID);
  if (
    current?.revision !== cached?.revision ||
    current?.pending !== cached?.pending ||
    (current && !sameProgress(current.progress, cached?.progress ?? null))
  )
    return;
  if (progress) writeLocalProgress(userID, progress, false, revision);
  else clearLocalProgress(userID);
}
