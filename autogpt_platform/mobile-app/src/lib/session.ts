import { QueryCache, QueryClient } from "@tanstack/react-query";

import { clearHomeWidget } from "@/features/homeWidget/homeWidget";
import { clearAllDrafts } from "@/features/chat/drafts";
import { clearHomeDraft } from "@/features/home/homeDraft";
import { releaseHeldPrompt } from "@/features/promptLink/heldPrompt";
import { clearShortcutExperts } from "@/features/shortcuts/shortcutExperts";
import { endTaskActivities } from "@/features/taskActivity/taskActivity";
import { resetAnalytics } from "@/lib/analytics/client";
import { billingKeys } from "@/lib/api/billing";
import { chatKeys } from "@/lib/api/chat";
import { ApiError, onPlanRequired } from "@/lib/api/client";
import { expertKeys } from "@/lib/api/experts";
import { SignedOutError } from "@/lib/auth/errors";
import { confirmSession, endSession } from "@/lib/auth/nativeSession";
import { clearAccessToken } from "@/lib/auth/token";
import { clearDeliveredNotifications } from "@/lib/deliveredNotifications";
import { PERSIST_MAX_AGE_MS, queryPersister } from "@/lib/queryPersist";
import { clearSharedFiles } from "@/lib/sharedFiles";

const SIGN_OUT_TIMEOUT_MS = 8_000;

let pendingSignOut: Promise<void> | null = null;
let generation = 0;

export const queryClient = new QueryClient({
  queryCache: new QueryCache({
    onError(error) {
      if (isSessionGone(error)) void signOut();
    },
  }),
  defaultOptions: { queries: { retry: 1 } },
});

// Saved queries must outlive the save, or they are dropped from it unseen.
queryClient.setQueryDefaults(chatKeys.sessions, { gcTime: PERSIST_MAX_AGE_MS });
queryClient.setQueryDefaults(["chat", "session"], { gcTime: PERSIST_MAX_AGE_MS });
queryClient.setQueryDefaults(expertKeys.list, { gcTime: PERSIST_MAX_AGE_MS });

// A 402 means the plan ended while the app was open: ask again, and the
// root layout swaps Home for the no-plan screen if the answer changed.
onPlanRequired(() => {
  void queryClient.invalidateQueries({ queryKey: billingKeys.all });
});

/** Several failing queries can ask at once; they share one sign-out. */
export function signOut() {
  if (!pendingSignOut) {
    pendingSignOut = clearSession().finally(() => {
      pendingSignOut = null;
    });
  }
  return pendingSignOut;
}

/** At launch: a session ended elsewhere (a password reset, say) ends here too. */
export async function signOutIfSessionEnded() {
  if (!(await confirmSession())) await signOut();
}

/**
 * Changes on every sign-out. A request started before one must not write its
 * answer into the cache after it, or the old account's data comes back.
 */
export function sessionGeneration() {
  return generation;
}

/** Resolves once no sign-out is in flight, so a new sign-in can't be undone by it. */
export async function whenSignedOut() {
  await pendingSignOut;
}

// apiRequest already retried once with a fresh token, so a 401 here means
// the session itself is dead.
export function isSessionGone(error: unknown) {
  if (error instanceof SignedOutError) return true;
  return error instanceof ApiError && error.status === 401;
}

async function clearSession() {
  // The local session goes first, so a slow network can't leave the old
  // user's data on screen.
  generation += 1;
  clearAccessToken();
  void queryClient.cancelQueries();
  queryClient.clear();
  void queryPersister.removeClient();
  clearSharedFiles();
  clearHomeDraft();
  clearShortcutExperts();
  clearHomeWidget();
  clearAllDrafts();
  releaseHeldPrompt();
  clearDeliveredNotifications();
  endTaskActivities();
  resetAnalytics();
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), SIGN_OUT_TIMEOUT_MS);
  try {
    await endSession(controller.signal);
  } catch {
    // Offline, timed out or refused: the local session is already gone.
  } finally {
    clearTimeout(timeout);
    // A query in flight during the request can have refilled the cache.
    clearAccessToken();
    queryClient.clear();
    clearShortcutExperts();
    clearHomeWidget();
    await queryPersister.removeClient();
  }
}
