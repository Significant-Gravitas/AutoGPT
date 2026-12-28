import { Cancel01Icon, Tick02Icon } from "@hugeicons/core-free-icons";
import type { HomeAttentionItem } from "@/app/api/__generated__/models/homeAttentionItem";
import { Button } from "@/components/atoms/Button/Button";
import { TeamExpertActions } from "./TeamExpertActions";

interface Props {
  item: HomeAttentionItem;
  isProcessing: boolean;
  confirmDecline: boolean;
  onApprove: () => void;
  onDecline: () => void;
  onDeclineBlur: () => void;
  approveVariant?: "primary" | "secondary";
}

export function AttentionRowActions({
  item,
  isProcessing,
  confirmDecline,
  onApprove,
  onDecline,
  onDeclineBlur,
  approveVariant = "primary",
}: Props) {
  if (item.team_expert)
    return <TeamExpertActions item={item} action={item.team_expert} />;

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
      <Button
        variant={approveVariant}
        size="icon-sm"
        shape="soft"
        leadingIcon={Tick02Icon}
        disabled={isProcessing}
        aria-label={`Approve: ${item.title}`}
        onClick={onApprove}
      />
      <Button
        variant={confirmDecline ? "destructive" : "icon"}
        size="icon-sm"
        shape="soft"
        leadingIcon={Cancel01Icon}
        disabled={isProcessing}
        aria-label={`${confirmDecline ? "Confirm decline" : "Decline"}: ${item.title}`}
        onClick={onDecline}
        onBlur={onDeclineBlur}
      />
    </>
  );
}
