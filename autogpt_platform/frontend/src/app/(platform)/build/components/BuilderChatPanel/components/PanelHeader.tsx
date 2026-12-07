import { Button } from "@/components/atoms/Button/Button";
import { RightPanelHeader } from "@/components/layout/RightPanel/RightPanelHeader";
import { BubbleChatIcon, RefreshIcon } from "@hugeicons/core-free-icons";

interface Props {
  onClose: () => void;
  canRevert: boolean;
  revertTargetVersion: number | null;
  onRevert: () => void;
}

export function PanelHeader({
  onClose,
  canRevert,
  revertTargetVersion,
  onRevert,
}: Props) {
  return (
    <RightPanelHeader
      title="Chat with Builder"
      icon={BubbleChatIcon}
      closeLabel="Close chat"
      onClose={onClose}
      actions={
        canRevert ? (
          <Button
            variant="ghost"
            size="xs"
            shape="soft"
            onClick={onRevert}
            leadingIcon={RefreshIcon}
            aria-label={
              revertTargetVersion != null
                ? `Revert to version ${revertTargetVersion}`
                : "Revert to previous version"
            }
            title="Revert to the workflow version that was active before the last edit"
          >
            Revert
          </Button>
        ) : null
      }
    />
  );
}
