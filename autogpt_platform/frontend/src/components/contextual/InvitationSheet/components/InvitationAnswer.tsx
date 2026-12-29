import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";
import { buttonWithName } from "@/services/org-team/invitation-words";

interface Props {
  orgName: string;
  /** Until when it stays open, under the buttons. */
  note: string;
  refusal: string | null;
  isDeclining: boolean;
  isJoining: boolean;
  isSendingDecline: boolean;
  /** On a phone the buttons go under each other, as wide as the sheet. */
  isStackedOnPhone?: boolean;
  onJoin: () => void;
  onNotNow: () => void;
  onAskToDecline: () => void;
  onDecline: () => void;
  onKeep: () => void;
}

export function InvitationAnswer({
  orgName,
  note,
  refusal,
  isDeclining,
  isJoining,
  isSendingDecline,
  isStackedOnPhone = false,
  onJoin,
  onNotNow,
  onAskToDecline,
  onDecline,
  onKeep,
}: Props) {
  if (isDeclining) {
    return (
      <div
        role="group"
        aria-label="Decline this invitation"
        className="flex flex-col gap-3 rounded-lg bg-surface-muted p-4"
      >
        <Text variant="body">
          Decline this invitation? To join later you would need a new one.
        </Text>
        <div className="flex flex-wrap items-center gap-2">
          <Button
            variant="secondary"
            size="small"
            loading={isSendingDecline}
            onClick={onDecline}
          >
            Decline
          </Button>
          <Button
            variant="ghost"
            size="small"
            tone="secondary"
            disabled={isSendingDecline}
            onClick={onKeep}
          >
            Keep it
          </Button>
        </div>
      </div>
    );
  }

  const buttonClass = isStackedOnPhone ? "max-md:w-full" : undefined;
  return (
    <>
      {refusal ? (
        <Text variant="small" tone="secondary" role="alert">
          {refusal}
        </Text>
      ) : null}
      <div
        className={cn(
          "flex flex-wrap items-center gap-2",
          isStackedOnPhone && "max-md:flex-col",
        )}
      >
        <Button className={buttonClass} loading={isJoining} onClick={onJoin}>
          {isJoining ? "Joining…" : buttonWithName("Join", orgName)}
        </Button>
        <Button
          variant="secondary"
          className={buttonClass}
          disabled={isJoining}
          onClick={onNotNow}
        >
          Not now
        </Button>
      </div>
      <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1">
        <Text variant="small" tone="muted">
          {note}
        </Text>
        <Button
          variant="link-quiet"
          size="inline-xs"
          tone="secondary"
          disabled={isJoining}
          onClick={onAskToDecline}
        >
          Decline instead
        </Button>
      </div>
    </>
  );
}
