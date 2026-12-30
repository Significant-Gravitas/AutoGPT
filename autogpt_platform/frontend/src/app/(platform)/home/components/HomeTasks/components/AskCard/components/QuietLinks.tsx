import { Button } from "@/components/atoms/Button/Button";

interface Props {
  onOpenInChat?: () => void;
  onSkip?: () => void;
  disabled?: boolean;
}

/** "Open in chat" and "Skip for now", quiet at the left under the buttons;
 *  the first one's words line up with the card's text. */
export function QuietLinks({ onOpenInChat, onSkip, disabled }: Props) {
  if (!onOpenInChat && !onSkip) return null;
  return (
    <div className="mt-2 -ml-3 flex flex-wrap justify-start gap-1">
      {onOpenInChat ? (
        <Button
          variant="ghost"
          size="small"
          tone="quiet"
          className="min-w-0"
          disabled={disabled}
          onClick={onOpenInChat}
        >
          Open in chat
        </Button>
      ) : null}
      {onSkip ? (
        <Button
          variant="ghost"
          size="small"
          tone="quiet"
          className="min-w-0"
          disabled={disabled}
          onClick={onSkip}
        >
          Skip for now
        </Button>
      ) : null}
    </div>
  );
}
