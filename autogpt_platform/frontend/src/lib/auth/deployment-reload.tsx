import { Button } from "@/components/atoms/Button/Button";
import { toast } from "@/components/molecules/Toast/use-toast";
import { environment } from "@/services/environment";
import { SessionKey } from "@/services/storage/session-storage";

const DEPLOYMENT_RELOAD_COOLDOWN_MS = 60_000;
// Stored in place of the reload's timestamp once the page it loaded was
// rejected too: reloading can't fix that, so it isn't tried again in this tab.
const RELOAD_DID_NOT_HELP = "did-not-help";

let hasPromptedForRefresh = false;
let reloadRequested = false;

/**
 * Reloads the page so it picks up the deployment the server is now running.
 *
 * A guard in sessionStorage stops a server that keeps rejecting this bundle
 * from trapping the tab in a reload loop: a rejection within the cooldown
 * means the reload didn't help, and from then on the user is asked to refresh
 * instead. They're also asked when the guard can't be kept across a reload
 * (storage blocked). Returns whether the page is reloading.
 */
export function reloadForNewDeployment(
  reload: () => void = () => window.location.reload(),
): boolean {
  if (environment.isServerSide()) return false;
  // A second caller before the page unloads would read this reload's own guard
  // as a reload that didn't help, and turn auto-reload off in this tab.
  if (reloadRequested) return true;

  const guard = readReloadGuard();
  if (guard !== RELOAD_DID_NOT_HELP) {
    const coolingDown =
      Date.now() - Number(guard ?? 0) < DEPLOYMENT_RELOAD_COOLDOWN_MS;
    if (coolingDown) {
      writeReloadGuard(RELOAD_DID_NOT_HELP);
    } else if (writeReloadGuard(String(Date.now()))) {
      reloadRequested = true;
      reload();
      return true;
    }
  }

  promptForNewDeployment(reload);
  return false;
}

// Next's `unstable_isUnrecognizedActionError` uses `instanceof`; the name check
// also holds when the error crosses a module or bundle boundary.
export function isUnrecognizedActionError(error: unknown): boolean {
  return error instanceof Error && error.name === "UnrecognizedActionError";
}

// The guard goes straight to the browser's sessionStorage, not the safe
// wrapper: the wrapper falls back to memory, which the reload itself wipes.
function readReloadGuard(): string | null {
  try {
    return window.sessionStorage.getItem(SessionKey.DEPLOYMENT_RELOAD_AT);
  } catch {
    return null;
  }
}

function writeReloadGuard(value: string): boolean {
  try {
    window.sessionStorage.setItem(SessionKey.DEPLOYMENT_RELOAD_AT, value);
    return (
      window.sessionStorage.getItem(SessionKey.DEPLOYMENT_RELOAD_AT) === value
    );
  } catch {
    return false;
  }
}

/** Asks the user to refresh, once per page load, without reloading the page. */
export function promptForNewDeployment(
  reload: () => void = () => window.location.reload(),
): void {
  if (hasPromptedForRefresh) return;
  hasPromptedForRefresh = true;
  toast({
    title: "A new version of AutoGPT is available",
    description: "Refresh the page to keep going.",
    duration: Infinity,
    action: (
      <Button variant="secondary" size="small" onClick={reload}>
        Refresh
      </Button>
    ),
  });
}

/**
 * Moves the tab onto the deployment the server now runs, when something the
 * page does on its own (the live-updates connection, a session check) finds
 * this build gone. A hidden tab reloads, behind reloadForNewDeployment's guard.
 * A tab the user is looking at is only asked to refresh, since a reload could
 * lose what they are typing or building. Every part of the page that notices
 * a deploy hands off here, so one deploy reloads the tab or asks once,
 * whichever part notices it first. Returns whether the page is reloading.
 */
export function handOffToNewDeployment(): boolean {
  if (environment.isServerSide()) return false;
  if (document.visibilityState === "visible") {
    promptForNewDeployment();
    return false;
  }
  return reloadForNewDeployment();
}

/**
 * Calls a server action. When the server no longer knows it, because a deploy
 * changed this build's action IDs, the page reloads once onto the build the
 * server runs, behind reloadForNewDeployment's guard. Unlike a hand-off, this
 * reloads a tab the user is looking at: they asked for the action, and it
 * can't succeed on this build. The returned promise then never settles, as the
 * page is going away. If the guard asks the user to refresh instead, the
 * action's error is thrown for the caller to handle.
 */
export async function callServerAction<T>(
  action: () => Promise<T>,
): Promise<T> {
  try {
    return await action();
  } catch (error) {
    if (isUnrecognizedActionError(error) && reloadForNewDeployment()) {
      return await new Promise<never>(() => {});
    }
    throw error;
  }
}
