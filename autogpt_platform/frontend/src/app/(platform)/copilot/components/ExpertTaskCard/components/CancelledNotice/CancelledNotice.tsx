import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { Cancel01Icon, ViewOffIcon } from "@hugeicons/core-free-icons";
import { statusLabel, type ExpertTaskCancelReason } from "../../helpers";

interface Props {
  reason: ExpertTaskCancelReason;
  expertName: string;
  /** Explain where replies go; off outside the Expert's own chat. */
  withNote?: boolean;
}

export function CancelledNotice({
  reason,
  expertName,
  withNote = true,
}: Props) {
  const untracked = reason === "untracked";
  return (
    <div
      data-testid="expert-task-cancelled"
      className="flex flex-col gap-1 rounded-xl bg-surface-muted px-3.5 py-3"
    >
      <div className="flex items-center gap-2" aria-hidden="true">
        <Icon
          icon={untracked ? ViewOffIcon : Cancel01Icon}
          size={16}
          tone="muted"
        />
        <Text as="span" variant="body" weight="medium" tone="secondary">
          {statusLabel("cancelled", reason)}
        </Text>
      </div>
      {untracked && withNote ? (
        <Text variant="body" tone="muted">
          {expertName} will answer here in the chat and nothing shows on Home.
        </Text>
      ) : null}
    </div>
  );
}
