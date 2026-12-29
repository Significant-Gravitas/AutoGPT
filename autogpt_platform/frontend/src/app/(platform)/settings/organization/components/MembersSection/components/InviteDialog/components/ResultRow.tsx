import {
  Alert02Icon,
  Tick02Icon,
  UserCheck01Icon,
} from "@hugeicons/core-free-icons";

import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";

import { ASK_FOR_SEATS_URL } from "../../../plan";
import { ShareLinkButton } from "../../ShareLinkButton";
import type { Outcome, Result } from "../results";

interface Props {
  result: Result;
  orgName: string;
  isRetrying: boolean;
  onRetry: () => void;
}

export function ResultRow({ result, orgName, isRetrying, onRetry }: Props) {
  const { email, outcome } = result;
  return (
    <li className="flex items-center gap-3 py-3">
      <OutcomeIcon outcome={outcome} />
      <span className="flex min-w-0 flex-1 flex-col">
        <Text as="span" variant="body" weight="medium" className="truncate">
          {email}
        </Text>
        <Text as="span" variant="small" tone="secondary">
          {outcomeText(outcome)}
        </Text>
      </span>
      {outcome.kind === "sent" ? (
        <ShareLinkButton
          sent={outcome.sent}
          orgName={orgName}
          variant="secondary"
          size="small"
        />
      ) : null}
      {outcome.kind === "no-seat" ? (
        <Button
          as="NextLink"
          href={ASK_FOR_SEATS_URL}
          variant="secondary"
          size="small"
        >
          Ask for more seats
        </Button>
      ) : null}
      {outcome.kind === "failed" ? (
        <Button
          variant="secondary"
          size="small"
          loading={isRetrying}
          onClick={onRetry}
        >
          Try again
        </Button>
      ) : null}
    </li>
  );
}

function outcomeText(outcome: Outcome) {
  if (outcome.kind !== "sent") return outcome.reason;
  return outcome.sent.isEmailed
    ? `Emailed. They have until ${outcome.sent.until}.`
    : "Not emailed. Send them the link yourself.";
}

function OutcomeIcon({ outcome }: { outcome: Outcome }) {
  if (outcome.kind === "not-needed")
    return (
      <Icon
        icon={UserCheck01Icon}
        size={18}
        tone="muted"
        className="shrink-0"
      />
    );
  if (outcome.kind === "sent" && outcome.sent.isEmailed)
    return (
      <Icon icon={Tick02Icon} size={18} tone="success" className="shrink-0" />
    );
  return (
    <Icon icon={Alert02Icon} size={18} tone="warning" className="shrink-0" />
  );
}
