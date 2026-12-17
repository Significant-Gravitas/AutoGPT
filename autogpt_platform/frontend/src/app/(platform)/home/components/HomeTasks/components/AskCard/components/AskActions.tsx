import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { CardError } from "../../CardError/CardError";

interface ActionButton {
  key: string;
  id: string;
  label: string;
  isPrimary: boolean;
  /** Approves the ticked parts of a group. */
  isApprove: boolean;
  isBusy: boolean;
  disabled: boolean;
  onClick: () => void;
}

interface Props {
  buttons: ActionButton[];
  /** False when another ask on the screen holds its primary button. */
  hasPrimary: boolean;
  reason: string | null;
  reasonId: string;
  /** Id of the fact naming the task, which describes every button. */
  namedBy?: string;
  /** Id of the ticked parts by name, which describes only the approve
   *  button: declining acts on every part. */
  partsId?: string;
  /** Why the last answer did not land; the card stays for another try. */
  error?: string | null;
}

/** The card's one or two buttons, each saying what will happen: the first
 *  is the screen's one primary button, the second secondary. Where another
 *  ask holds it, both are secondary. */
export function AskActions({
  buttons,
  hasPrimary,
  reason,
  reasonId,
  namedBy,
  partsId,
  error,
}: Props) {
  if (!buttons.length && !error) return null;
  return (
    <div className="mt-auto flex flex-col pt-4">
      <div className="flex flex-wrap gap-2">
        {buttons.map((button) => (
          <Button
            key={button.key}
            id={button.id}
            variant={hasPrimary && button.isPrimary ? "primary" : "secondary"}
            disabled={button.disabled}
            loading={button.isBusy}
            aria-describedby={describedBy(
              namedBy,
              button.isApprove ? partsId : undefined,
              button.disabled && reason ? reasonId : undefined,
            )}
            onClick={button.onClick}
          >
            {button.label}
          </Button>
        ))}
      </div>
      {/* Always there, so a reason that comes later is read out: the
          pressed button goes disabled and focus leaves it. */}
      <div aria-live="polite">
        {reason ? (
          <Text
            id={reasonId}
            variant="body-sm"
            tone="secondary"
            className="mt-2"
          >
            {reason}
          </Text>
        ) : null}
      </div>
      <CardError message={error ?? null} className="mt-2" />
    </div>
  );
}

function describedBy(...ids: (string | undefined)[]) {
  return ids.filter(Boolean).join(" ") || undefined;
}
