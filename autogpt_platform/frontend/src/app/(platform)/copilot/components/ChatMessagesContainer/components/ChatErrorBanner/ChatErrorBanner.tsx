import { Button } from "@/components/atoms/Button/Button";
import { useIsBillingEnabled } from "@/hooks/useIsBillingEnabled";
import { BillingLink } from "@/services/usageExperience/BillingLink";
import { useBillingOrg } from "@/services/usageExperience/useBillingOrg";

import { useChatUsageOrganization } from "../../../../ChatUsageOrganizationContext";
import {
  describeChatError,
  type ChatErrorAction,
} from "../../../../chatErrorGuidance";
import {
  thenSay,
  useReturnedMessagesStore,
  whereItIs,
} from "../../../../returnedMessages";
import { Text } from "@/components/atoms/Text/Text";

interface Props {
  error: Error;
  /** Sends the message again, where the guidance offers it. */
  onResend?: () => void;
}

export function ChatErrorBanner({ error, onResend }: Props) {
  const organizationId = useChatUsageOrganization();
  const { isTeamOrg } = useBillingOrg(organizationId);
  const guidance = describeChatError(error, { isTeamOrg });
  const isBillingEnabled = useIsBillingEnabled();
  // Without billing (most self-hosted installs) there are no plans to pick
  // and /settings/billing is a 404, so point at whoever runs the server.
  const noPlans = guidance.action === "plans" && !isBillingEnabled;
  const { title } = guidance;
  const action = noPlans ? null : guidance.action;
  const reason = noPlans
    ? "Ask whoever runs this server to set one up."
    : guidance.note;
  const returned = useReturnedMessagesStore((state) =>
    Object.values(state.messages)
      .flat()
      .find((message) => message.error === error),
  );
  const note = thenSay(
    reason,
    returned?.place && `${whereItIs(returned, "It")}.`,
  );
  return (
    <div
      data-testid="chat-error-banner"
      className="rounded-lg bg-error-surface p-4 text-body text-error-foreground"
    >
      <details>
        <summary className="cursor-pointer font-medium">{title}</summary>
        <pre className="mt-2 max-h-40 overflow-auto text-caption break-words whitespace-pre-wrap text-error-foreground">
          {error.message}
        </pre>
      </details>
      {note ? (
        <Text variant="small" leading="4" tone="muted" className="mt-1">
          {note}
        </Text>
      ) : null}
      {action === "resend" && onResend ? (
        <Button
          variant="secondary"
          size="small"
          className="mt-3"
          onClick={onResend}
        >
          {ACTION_LABELS.resend}
        </Button>
      ) : action === "plans" ? (
        <BillingLink
          organizationId={organizationId}
          variant="secondary"
          size="small"
          className="mt-3"
        >
          {ACTION_LABELS.plans}
        </BillingLink>
      ) : action && action !== "resend" ? (
        <Button
          as="NextLink"
          href={hrefFor(action)}
          variant="secondary"
          size="small"
          className="mt-3"
        >
          {ACTION_LABELS[action]}
        </Button>
      ) : null}
    </div>
  );
}

const ACTION_LABELS: Record<ChatErrorAction, string> = {
  "sign-in": "Sign in",
  "new-chat": "Start a new chat",
  plans: "See plans",
  resend: "Send again",
};

function hrefFor(action: Exclude<ChatErrorAction, "resend" | "plans">) {
  if (action === "new-chat") return "/copilot";
  const here =
    typeof window === "undefined"
      ? "/copilot"
      : `${window.location.pathname}${window.location.search}`;
  return `/login?next=${encodeURIComponent(here)}`;
}
