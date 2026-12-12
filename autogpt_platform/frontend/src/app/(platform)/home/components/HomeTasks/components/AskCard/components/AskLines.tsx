import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";

interface Props {
  whyNow?: string | null;
  note?: string | null;
  progress?: string | null;
}

/** What happens, under the ask, each as a plain grey line: why it asks now
 *  ("Nothing runs until you say so."), the card's note, and what the
 *  answers came to so far. No pill and no colour: the buttons say the
 *  rest. */
export function AskLines({ whyNow, note, progress }: Props) {
  const lines = [whyNow, note, progress ? `So far: ${progress}` : null].filter(
    (line): line is string => Boolean(line),
  );
  return lines.map((line, index) => (
    <Text
      key={line}
      variant="body-md"
      tone="secondary"
      className={cn("text-pretty break-words", index > 0 && "mt-1")}
    >
      {line}
    </Text>
  ));
}
