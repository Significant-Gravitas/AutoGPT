import { Text } from "@/components/atoms/Text/Text";

interface Props {
  message: string;
}

/** In a chat of an organization the person can't work in any more, where no
 *  plan, payment or retry of theirs would help. */
export function LostOrganizationNotice({ message }: Props) {
  return (
    <section
      role="status"
      aria-label="Usage notice"
      className="mx-auto w-full rounded-2xl border border-border-base bg-surface p-5 shadow-sm"
    >
      <Text variant="lead" weight="medium">
        {message}
      </Text>
      <Text tone="muted" variant="small" leading="5" className="mt-2">
        This chat belongs to it, so nothing new can be sent here.
      </Text>
    </section>
  );
}
