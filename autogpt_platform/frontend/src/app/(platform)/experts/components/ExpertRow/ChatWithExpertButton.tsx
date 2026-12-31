import { Button } from "@/components/atoms/Button/Button";
import { BubbleChatIcon } from "@hugeicons/core-free-icons";

interface Props {
  name: string;
  isDisabled: boolean;
  onClick: () => void;
}

export function ChatWithExpertButton({ name, isDisabled, onClick }: Props) {
  return (
    <Button
      variant="secondary"
      size="icon-sm"
      leadingIcon={BubbleChatIcon}
      aria-label={`Chat with ${name}`}
      withTooltip={false}
      disabled={isDisabled}
      onClick={onClick}
    />
  );
}
