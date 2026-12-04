import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { CardError } from "../AskCard/components/AskActions";

interface Props {
  ask: string;
  button: string;
  busyKey: string | null;
  error: string | null;
  onAnswer: (accept: boolean) => void;
}

/** The one next step a finished task offers, asked by its Expert. */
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
            className="min-w-0 flex-1 basis-32"
            loading={busyKey === "accept"}
            disabled={busyKey === "decline"}
            onClick={() => onAnswer(true)}
          >
            {button}
          </Button>
          <Button
            variant="secondary"
            className="min-w-0 flex-1 basis-32"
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
