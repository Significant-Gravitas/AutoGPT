import {
  Alert02Icon,
  Tick02Icon,
  UserCheck01Icon,
} from "@hugeicons/core-free-icons";
import { useState } from "react";

import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";

import { ASK_FOR_SEATS_URL } from "../../../plan";
import { LinkBox } from "../../LinkBox";
import { ShareLinkButton } from "../../ShareLinkButton";
import type { Outcome, Result } from "../results";

interface Props {
  result: Result;
  orgName: string;
  /** How many of them all got no seat. */
  missingSeats: number;
  isRetrying: boolean;
  canRetry: boolean;
  onRetry: () => void;
}

export function ResultRow({
  result,
  orgName,
  missingSeats,
  isRetrying,
  canRetry,
  onRetry,
}: Props) {
  const { email, outcome } = result;
  const [isLinkShown, setIsLinkShown] = useState(false);
  return (
    <li className="flex flex-col gap-3 py-3">
      <div className="flex items-center gap-3">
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
            onFailed={() => setIsLinkShown(true)}
          />
        ) : null}
        {outcome.kind === "no-seat" && canRetry ? (
          <Button
            as="NextLink"
            href={`${ASK_FOR_SEATS_URL}&count=${missingSeats}`}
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
            disabled={!canRetry}
            onClick={onRetry}
          >
            Try again
          </Button>
        ) : null}
      </div>
      {isLinkShown && outcome.kind === "sent" ? (
        <LinkBox link={outcome.sent.link} />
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
