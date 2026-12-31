import { Tick02Icon } from "@hugeicons/core-free-icons";

import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";

interface Props {
  teamName: string;
  isDisabled: boolean;
  onUndo: () => void;
}

export function ChangesSent({ teamName, isDisabled, onUndo }: Props) {
  return (
    <div className="flex items-center gap-2 rounded-xl bg-surface-muted py-1.5 pr-1.5 pl-3">
      <Icon icon={Tick02Icon} size={16} tone="success" className="shrink-0" />
      <Text
        variant="small"
        tone="secondary"
        role="status"
        className="min-w-0 flex-1 break-words"
      >
        {teamName} now has it as it is today.
      </Text>
      <Button
        variant="ghost"
        size="row"
        disabled={isDisabled}
        onClick={onUndo}
        className="shrink-0"
      >
        Undo
      </Button>
    </div>
  );
}
