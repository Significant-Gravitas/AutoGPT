import { Cancel01Icon, Tick02Icon } from "@hugeicons/core-free-icons";
import type { HomeAttentionItem } from "@/app/api/__generated__/models/homeAttentionItem";
import { Button } from "@/components/atoms/Button/Button";
import { ReadOnlyReasonTooltip } from "@/app/(platform)/library/agents/[id]/components/NewAgentLibraryView/components/ReadOnlyReasonTooltip";
import { TeamExpertActions } from "./TeamExpertActions";

interface Props {
  item: HomeAttentionItem;
  isProcessing: boolean;
  offReason: string | null;
  confirmDecline: boolean;
  // Without it the row can't be approved here, only opened.
  onApprove?: () => void;
  onDecline: () => void;
  onDeclineBlur: () => void;
}

export function AttentionRowActions({
  item,
  isProcessing,
  offReason,
  confirmDecline,
  onApprove,
  onDecline,
  onDeclineBlur,
}: Props) {
  if (item.team_expert)
    return (
      <TeamExpertActions
        item={item}
        expertName={item.expert?.name ?? "The expert"}
        // Asked for only after a person's pause, and that is then the sentence.
        whoPausedIt={item.description}
        action={item.team_expert}
        offReason={offReason}
      />
    );

  const primaryAction = (
    <Button
      as="NextLink"
      href={item.primary_action.href}
      variant="secondary"
      size="row"
    >
      {item.primary_action.label}
    </Button>
  );

  if (item.kind !== "approval" || !item.review) {
    return primaryAction;
  }

  return (
    <>
      {primaryAction}
      {onApprove && (
        <ReadOnlyReasonTooltip reason={offReason}>
          <Button
            variant="primary"
            size="icon-sm"
            shape="soft"
            leadingIcon={Tick02Icon}
            disabled={isProcessing || offReason !== null}
            withTooltip={!offReason}
            aria-label={`Approve: ${item.title}`}
            onClick={onApprove}
          />
        </ReadOnlyReasonTooltip>
      )}
      <ReadOnlyReasonTooltip reason={offReason}>
        <Button
          variant={confirmDecline && !offReason ? "destructive" : "icon"}
          size="icon-sm"
          shape="soft"
          leadingIcon={Cancel01Icon}
          disabled={isProcessing || offReason !== null}
          withTooltip={!offReason}
          aria-label={`${confirmDecline ? "Confirm decline" : "Decline"}: ${item.title}`}
          onClick={onDecline}
          onBlur={onDeclineBlur}
        />
      </ReadOnlyReasonTooltip>
    </>
  );
}
