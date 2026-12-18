import { Text } from "@/components/atoms/Text/Text";

/** Under a change to a value read from a linked row, which runs no rule. */
export function LookedUpNote() {
  return (
    <Text variant="small" tone="muted">
      Rules don&rsquo;t run on values looked up from a linked row.
    </Text>
  );
}
