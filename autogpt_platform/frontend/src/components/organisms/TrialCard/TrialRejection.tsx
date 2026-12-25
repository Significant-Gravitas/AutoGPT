import type { TrialRejectionReason } from "@/app/api/__generated__/models/trialRejectionReason";
import { Text } from "@/components/atoms/Text/Text";
import { Button } from "@/components/atoms/Button/Button";
import { TrialTitle } from "./TrialTitle/TrialTitle";

interface Props {
  reason: TrialRejectionReason;
}

const REJECTION_COPY: Record<
  TrialRejectionReason,
  { title: string; detail: string }
> = {
  intro_offer_already_used: {
    title: "This introductory offer has already been used",
    detail:
      "This card or account has already redeemed an introductory offer. Each card and account can use one introductory offer.",
  },
  card_verification_failed: {
    title: "We couldn’t verify your card for this trial",
    detail:
      "Your card could not be verified for trial eligibility, so this trial was not activated.",
  },
  prepaid_card: {
    title: "Trials don’t accept prepaid cards",
    detail:
      "The card on this trial is prepaid, so the trial was ended. Trials need a credit or debit card.",
  },
};

const UNKNOWN_REASON_COPY = {
  title: "This trial was ended",
  detail: "We couldn’t keep this trial active.",
};

export function TrialRejection({ reason }: Props) {
  // A backend deployed ahead of this page can send a reason it doesn't know.
  const { title, detail } = REJECTION_COPY[reason] ?? UNKNOWN_REASON_COPY;
  return (
    <div
      role="status"
      data-slot="trial-rejection"
      className="flex flex-col gap-3"
    >
      <TrialTitle>{title}</TrialTitle>
      <Text variant="body" tone="emphasis">
        {detail}
      </Text>
      <Text variant="body" tone="emphasis">
        This trial will not convert to a paid subscription. You can choose a
        paid plan below. If you think this is a mistake, contact support.
      </Text>
      <Button
        as="NextLink"
        href="https://discord.gg/autogpt"
        target="_blank"
        rel="noopener noreferrer"
        variant="outline"
        size="small"
        className="self-start"
      >
        Contact support
      </Button>
    </div>
  );
}
