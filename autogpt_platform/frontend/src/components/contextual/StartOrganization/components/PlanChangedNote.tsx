import { Text } from "@/components/atoms/Text/Text";

/** Above the button: where they have just pressed, with the terms perhaps
 * scrolled out of sight. */
export function PlanChangedNote() {
  return (
    <Text variant="small" weight="medium" tone="warning-strong" role="alert">
      Your team plan changed while this page was open, so nothing was created.
      Check the terms above, then create it. If you didn&apos;t expect the
      change, reply to the person you bought it from.
    </Text>
  );
}
