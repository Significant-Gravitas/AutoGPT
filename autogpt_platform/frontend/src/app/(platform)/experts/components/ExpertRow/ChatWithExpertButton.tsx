import { ReadOnlyReasonTooltip } from "@/app/(platform)/library/agents/[id]/components/NewAgentLibraryView/components/ReadOnlyReasonTooltip";
import { Button } from "@/components/atoms/Button/Button";
import { BubbleChatIcon } from "@hugeicons/core-free-icons";

interface Props {
  name: string;
  /** Why no chat can start. */
  offReason: string | null;
  onClick: () => void;
}

export function ChatWithExpertButton({ name, offReason, onClick }: Props) {
  return (
    <ReadOnlyReasonTooltip reason={offReason}>
      <Button
        variant="secondary"
        size="icon-sm"
        leadingIcon={BubbleChatIcon}
        aria-label={`Chat with ${name}`}
        withTooltip={false}
        disabled={offReason !== null}
        onClick={onClick}
      />
    </ReadOnlyReasonTooltip>
  );
}
