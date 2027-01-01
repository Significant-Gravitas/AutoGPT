import { toast } from "@/components/molecules/Toast/use-toast";
import { ApiError } from "@/lib/autogpt-server-api/helpers";
import { paywallDetail } from "./paywall-detail";
import {
  MaxRequiredDescription,
  PAYWALL_TOAST_KEY,
  PaywallToastAction,
  PlanRequiredDescription,
} from "./PaywallToast";

const CHATGPT_PROVIDER = "codex";
// Opens the Max upgrade confirmation for a Pro user; anyone else gets the
// billing page.
const MAX_UPGRADE_PATH = "/settings/billing?upgrade=MAX";

// Named so the user knows which connect was refused; anything not listed is a
// plain service. Microsoft 365 Copilot connects through the account's one
// Microsoft connection, which also covers mail, calendar and files, so the
// title names Microsoft.
const NAMED_CONNECT_TITLES: Record<string, string> = {
  microsoft: "Connecting Microsoft needs an active plan",
};

export const PAYWALL_TOAST_DURATION_MS = 15_000;

/** The backend answers 402 when the account has no plan (or its trial
 *  lapsed), or, in a team organization, when the organization has none.
 *  Retrying can never succeed, so it gets a way forward instead of a
 *  "try again". */
export function isPaywallError(error: unknown): error is ApiError {
  return error instanceof ApiError && error.status === 402;
}

/** Shows the plan toast and returns true when `error` is a 402, so a caller
 *  can skip its own failure toast. `refusedOrgID` is the organization the request
 *  went to, null for the person's own place: by the time it is refused, another
 *  one can be open. Without it the message speaks of the open one. */
export function toastIfPlanRequired(
  error: unknown,
  title: string,
  refusedOrgID?: string | null,
) {
  if (!isPaywallError(error)) return false;
  toast({
    title,
    description: (
      <PlanRequiredDescription
        detail={paywallDetail(error)}
        organizationId={refusedOrgID}
      />
    ),
    variant: "destructive",
    duration: PAYWALL_TOAST_DURATION_MS,
    replaceKey: PAYWALL_TOAST_KEY,
    action: <PaywallToastAction organizationId={refusedOrgID} />,
  });
  return true;
}

/** The plan toast for a refused connect. ChatGPT needs Max or higher, so
 *  "needs an active plan" would tell a paying user they have no plan; a
 *  named subscription says which one was refused. `refusedOrgID` is as in
 *  `toastIfPlanRequired`, and has to be said: a sign-in takes minutes. */
export function toastIfConnectPlanRequired(
  error: unknown,
  provider: string,
  refusedOrgID: string | null,
) {
  if (provider !== CHATGPT_PROVIDER) {
    return toastIfPlanRequired(
      error,
      Object.hasOwn(NAMED_CONNECT_TITLES, provider)
        ? NAMED_CONNECT_TITLES[provider]
        : "Connecting a service needs an active plan",
      refusedOrgID,
    );
  }
  if (!isPaywallError(error)) return false;
  toast({
    title: "Connecting ChatGPT needs a Max plan",
    description: <MaxRequiredDescription />,
    variant: "destructive",
    duration: PAYWALL_TOAST_DURATION_MS,
    replaceKey: PAYWALL_TOAST_KEY,
    action: (
      <PaywallToastAction label="Upgrade to Max" href={MAX_UPGRADE_PATH} />
    ),
  });
  return true;
}
