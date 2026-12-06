import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { CardError } from "../../CardError/CardError";

interface ActionButton {
  key: string;
  id: string;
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
  /** The fact naming the task the buttons act on, which describes them. */
  namedBy?: string;
  /** Why the last answer did not land; the card stays for another try. */
  error?: string | null;
}

/** The card's one or two buttons, each saying what will happen. */
export function AskActions({
  buttons,
  reason,
  reasonId,
  namedBy,
  error,
}: Props) {
  if (!buttons.length && !error) return null;
  return (
    <div className="mt-auto flex flex-col gap-2 pt-4">
      <div className="flex flex-wrap gap-2">
        {buttons.map((button) => (
          <Button
            key={button.key}
            id={button.id}
            variant={button.isPrimary ? "primary" : "secondary"}
            disabled={button.disabled}
            loading={button.isBusy}
            aria-describedby={describedBy(
              namedBy,
              button.disabled && reason ? reasonId : undefined,
            )}
            onClick={button.onClick}
            className="flex-auto"
          >
            {button.label}
          </Button>
        ))}
      </div>
      {reason ? (
        <Text id={reasonId} variant="body-sm" tone="secondary" align="center">
          {reason}
        </Text>
      ) : null}
      <CardError message={error ?? null} />
    </div>
  );
}

function describedBy(...ids: (string | undefined)[]) {
  return ids.filter(Boolean).join(" ") || undefined;
}
