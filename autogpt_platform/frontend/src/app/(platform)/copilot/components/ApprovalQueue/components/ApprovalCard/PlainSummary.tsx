import { Text } from "@/components/atoms/Text/Text";
import type { PlainWords } from "../../plainWords";

interface Props {
  words: PlainWords;
  // The code, as the card has it.
  below: string;
}

export function PlainSummary({ words, below }: Props) {
  return (
    <div className="flex flex-col gap-1 rounded-lg bg-surface-muted px-3 py-2.5">
      <Text variant="eyebrow" tone="muted">
        What it does
      </Text>
      <Text
        variant="body"
        weight="medium"
        tone="primary"
        className="text-pretty break-words"
      >
        {words.title}
      </Text>
      <Text variant="body" tone="body" className="text-pretty break-words">
        {words.does}
      </Text>
      <Text variant="body" tone="body" className="text-pretty break-words">
        {words.undo}
      </Text>
      <Text variant="small" tone="muted" className="mt-1">
        Automatic summary. It can be wrong; the {below} is below.
      </Text>
    </div>
  );
}
