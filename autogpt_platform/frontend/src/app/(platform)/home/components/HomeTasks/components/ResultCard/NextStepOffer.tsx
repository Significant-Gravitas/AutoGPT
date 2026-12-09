import { useId } from "react";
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

/** The one next step a finished task offers, as a quiet row under a
 *  hairline at the card's foot: the Expert's short question, a secondary
 *  button that says what will happen and a ghost "Not now". Never a
 *  primary button or a tinted box: the decision that needs the person
 *  holds the screen's one. The row is named by its question, so each
 *  result's "Not now" says which offer it turns down. */
export function NextStepOffer({
  ask,
  button,
  busyKey,
  error,
  onAnswer,
}: Props) {
  const askId = useId();
  return (
    <div
      role="group"
      aria-labelledby={askId}
      className="mt-auto flex flex-col gap-2 border-t border-separator pt-3"
    >
      <div className="flex flex-wrap items-center gap-x-1.5 gap-y-2">
        <Text
          id={askId}
          variant="body"
          tone="emphasis"
          className="min-w-36 flex-1 basis-full text-pretty @min-[440px]:basis-auto"
        >
          {ask}
        </Text>
        <Button
          variant="secondary"
          size="row"
          loading={busyKey === "accept"}
          disabled={busyKey === "decline"}
          onClick={() => onAnswer(true)}
        >
          {button}
        </Button>
        <Button
          variant="ghost"
          size="row"
          tone="quiet"
          loading={busyKey === "decline"}
          disabled={busyKey === "accept"}
          onClick={() => onAnswer(false)}
        >
          Not now
        </Button>
      </div>
      <CardError message={error} />
    </div>
  );
}
