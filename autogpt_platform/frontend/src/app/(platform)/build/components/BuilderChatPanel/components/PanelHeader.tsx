import { ReadOnlyReasonTooltip } from "@/app/(platform)/components/PlanLine/ReadOnlyReasonTooltip";
import { Button } from "@/components/atoms/Button/Button";
import {
  BubbleChatIcon,
  Cancel01Icon,
  RefreshIcon,
} from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";

interface Props {
  onClose: () => void;
  canRevert: boolean;
  revertTargetVersion: number | null;
  onRevert: () => void;
  // Why reverting is off while the organization's plan has stopped.
  revertOffReason?: string | null;
}

export function PanelHeader({
  onClose,
  canRevert,
  revertTargetVersion,
  onRevert,
  revertOffReason = null,
}: Props) {
  return (
    <div className="flex items-center justify-between border-b border-separator px-4 py-3">
      <div className="flex items-center gap-2">
        <Icon icon={BubbleChatIcon} size={18} tone="brand" />
        <Text
          variant="body"
          weight="semibold"
          leading="5"
          tone="body"
          as="span"
        >
          Chat with Builder
        </Text>
      </div>
      <div className="flex items-center gap-1">
        {canRevert && (
          <ReadOnlyReasonTooltip reason={revertOffReason}>
            <Button
              variant="ghost"
              size="small"
              onClick={onRevert}
              disabled={revertOffReason !== null}
              leftIcon={<Icon icon={RefreshIcon} size={14} />}
              aria-label={
                revertTargetVersion != null
                  ? `Revert to version ${revertTargetVersion}`
                  : "Revert to previous version"
              }
              title="Revert to the workflow version that was active before the last edit"
            >
              Revert
            </Button>
          </ReadOnlyReasonTooltip>
        )}
        <Button
          variant="ghost"
          size="icon"
          onClick={onClose}
          aria-label="Close"
        >
          <Icon icon={Cancel01Icon} size={16} />
        </Button>
      </div>
    </div>
  );
}
