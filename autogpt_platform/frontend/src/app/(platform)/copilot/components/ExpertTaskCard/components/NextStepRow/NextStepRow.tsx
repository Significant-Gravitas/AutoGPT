import { useId, type ReactNode } from "react";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";

interface Props {
  ask: string;
  button: string;
  /** The answer on its way, if one is: "accept" or "decline". */
  busy: string | null;
  onAccept?: () => void;
  onDecline?: () => void;
  /** Under the buttons, such as why the last answer did not land. */
  footer?: ReactNode;
  /** Layout only. */
  className?: string;
}

/** The one next step a finished task offers, as a quiet row under a
 *  hairline at the card's foot, the same on Home's result card and on the
 *  chat's task card: the Expert's short question, a secondary button that
 *  says what will happen and a ghost "Not now". Never a primary button or
 *  a tinted box: the decision that needs the person holds the screen's
 *  one. The row is named by its question, so each "Not now" says which
 *  offer it turns down. Its question takes the row's width below 440 px
 *  of the nearest size container, and the two buttons wrap together under
 *  it when they do not fit beside it. The two stay on one line: a long
 *  button's words wrap inside it, and "Not now" keeps its width. */
export function NextStepRow({
  ask,
  button,
  busy,
  onAccept,
  onDecline,
  footer,
  className,
}: Props) {
  const askId = useId();
  return (
    <div
      role="group"
      aria-labelledby={askId}
      className={cn(
        "flex flex-col gap-2 border-t border-separator pt-3",
        className,
      )}
    >
      <div className="flex flex-wrap items-center gap-x-1.5 gap-y-2">
        <Text
          id={askId}
          variant="body"
          tone="emphasis"
          className="min-w-36 flex-1 basis-full text-pretty break-words @min-[440px]:basis-auto"
        >
          {ask}
        </Text>
        <div className="flex min-w-0 flex-nowrap items-center gap-x-1.5">
          <Button
            variant="secondary"
            size="row"
            loading={busy === "accept"}
            disabled={busy === "decline" || !onAccept}
            onClick={onAccept}
            className="h-auto min-h-8 min-w-0 text-left whitespace-normal"
          >
            {button}
          </Button>
          <Button
            variant="ghost"
            size="row"
            tone="quiet"
            loading={busy === "decline"}
            disabled={busy === "accept" || !onDecline}
            onClick={onDecline}
            className="shrink-0"
          >
            Not now
          </Button>
        </div>
      </div>
      {footer}
    </div>
  );
}
