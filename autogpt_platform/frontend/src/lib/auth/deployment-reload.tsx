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

// What webpack's runtime throws when this bundle is asked for a module only a
// newer deployment has, e.g. while decoding a server action's reply: Firefox
// says `can't access property "call", e[d] is undefined`, Chrome and Safari
// that they can't read "call" of undefined.
const MISSING_WEBPACK_MODULE_MESSAGES = [
  /can't access property "call", .+ is undefined/,
  /Cannot read properties of undefined \(reading 'call'\)/,
  /undefined is not an object \(evaluating '.+\.call'\)/,
];

/**
 * Whether the error means the server now runs a deployment this bundle
 * can't talk to, so only loading the new build can help.
 */
export function isDeploymentSkewError(error: unknown): boolean {
  if (isUnrecognizedActionError(error)) return true;
  if (!(error instanceof Error)) return false;
  if (error.name === "ChunkLoadError") return true;
  return (
    error instanceof TypeError &&
    MISSING_WEBPACK_MODULE_MESSAGES.some((pattern) =>
      pattern.test(error.message),
    )
  );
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
