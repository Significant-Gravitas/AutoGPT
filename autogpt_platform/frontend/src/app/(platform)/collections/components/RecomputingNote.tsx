import { Text } from "@/components/atoms/Text/Text";

export function RecomputingNote() {
  return (
    <Text variant="small" tone="secondary" role="status">
      A changed formula is being worked out again for every row; some values are
      still the old ones.
    </Text>
  );
}
