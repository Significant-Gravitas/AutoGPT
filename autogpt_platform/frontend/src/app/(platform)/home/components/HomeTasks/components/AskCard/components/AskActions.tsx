import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";

interface ActionButton {
  key: string;
  label: string;
  isPrimary: boolean;
  disabled: boolean;
  onClick: () => void;
}

interface Props {
  buttons: ActionButton[];
  reason: string | null;
  reasonId: string;
}

/** The card's one or two buttons, each saying what will happen. */
export function AskActions({ buttons, reason, reasonId }: Props) {
  if (!buttons.length) return null;
  return (
    <div className="mt-auto flex flex-col gap-2 pt-4">
      <div className="flex flex-wrap gap-2">
        {buttons.map((button) => (
          <Button
            key={button.key}
            variant={button.isPrimary ? "primary" : "secondary"}
            disabled={button.disabled}
            aria-describedby={button.disabled && reason ? reasonId : undefined}
            onClick={button.onClick}
            className="min-w-0 flex-1 basis-36"
          >
            {button.label}
          </Button>
        ))}
      </div>
      {reason ? (
        <Text id={reasonId} variant="body-sm" tone="muted" align="center">
          {reason}
        </Text>
      ) : null}
    </div>
  );
}
