import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { CardError } from "../CardError/CardError";

interface Props {
  ask: string;
  button: string;
  busyKey: string | null;
  error: string | null;
  onAnswer: (accept: boolean) => void;
}

/** The one next step a finished task offers, asked by its Expert. Never a
 *  primary button: the decision that needs the person holds the screen's
 *  one. */
export function NextStepOffer({
  ask,
  button,
  busyKey,
  error,
  onAnswer,
}: Props) {
  return (
    <div className="mt-auto pt-4">
      <div className="flex flex-col gap-3 border-t border-separator pt-4">
        <Text variant="body-md" weight="medium" tone="primary">
          {ask}
        </Text>
        <div className="flex flex-wrap gap-2">
          <Button
            variant="secondary"
            className="flex-auto"
            loading={busyKey === "accept"}
            disabled={busyKey === "decline"}
            onClick={() => onAnswer(true)}
          >
            {button}
          </Button>
          <Button
            variant="ghost"
            tone="quiet"
            className="flex-auto"
            loading={busyKey === "decline"}
            disabled={busyKey === "accept"}
            onClick={() => onAnswer(false)}
          >
            Not now
          </Button>
        </div>
        <CardError message={error} />
      </div>
    </div>
  );
}
