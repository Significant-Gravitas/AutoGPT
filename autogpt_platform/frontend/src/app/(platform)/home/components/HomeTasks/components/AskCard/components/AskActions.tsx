import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";

interface ActionButton {
  key: string;
  label: string;
  isPrimary: boolean;
  isBusy: boolean;
  disabled: boolean;
  onClick: () => void;
}

interface Props {
  buttons: ActionButton[];
  reason: string | null;
  reasonId: string;
  /** Why the last answer did not land; the card stays for another try. */
  error?: string | null;
}

/** The card's one or two buttons, each saying what will happen. */
export function AskActions({ buttons, reason, reasonId, error }: Props) {
  if (!buttons.length && !error) return null;
  return (
    <div className="mt-auto flex flex-col gap-2 pt-4">
      <div className="flex flex-wrap gap-2">
        {buttons.map((button) => (
          <Button
            key={button.key}
            variant={button.isPrimary ? "primary" : "secondary"}
            disabled={button.disabled}
            loading={button.isBusy}
            aria-describedby={button.disabled && reason ? reasonId : undefined}
            onClick={button.onClick}
            className="min-w-0 flex-1 basis-32"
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
      <CardError message={error ?? null} />
    </div>
  );
}

/** Said where the buttons are, so it is read where the answer was given. */
export function CardError({ message }: { message: string | null }) {
  return (
    <div role="alert" className="empty:hidden">
      {message ? (
        <Text variant="body-sm" tone="error" align="center">
          {message}
        </Text>
      ) : null}
    </div>
  );
}
