import { Text } from "@/components/atoms/Text/Text";

const WORDS = {
  "changed-meanwhile":
    "Your team plan changed while this page was open. Check the terms above, then create it. If you didn't expect the change, reply to the person you bought it from.",
  changed:
    "Your team plan changed while this page was open, so nothing was created. Check the terms above, then create it. If you didn't expect the change, reply to the person you bought it from.",
  check: "Nothing was created yet. Check the terms above, then create it.",
  "no-terms":
    "We can't show your team plan's terms right now, so nothing was created. Try again in a moment. If that doesn't help, reply to the person you bought it from.",
  unchecked:
    "We couldn't check whether your organization was created. Check your connection and try again.",
};

export type PlanNotice = keyof typeof WORDS;

/** Above the button: where they press, with the terms perhaps scrolled out of
 * sight. */
export function PlanNote({ notice }: { notice: PlanNotice }) {
  return (
    <Text variant="small" weight="medium" tone="warning-strong" role="alert">
      {WORDS[notice]}
    </Text>
  );
}
