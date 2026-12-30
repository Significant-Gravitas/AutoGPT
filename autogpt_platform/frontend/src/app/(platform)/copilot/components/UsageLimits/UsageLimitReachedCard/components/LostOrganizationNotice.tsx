import { Text } from "@/components/atoms/Text/Text";
import { LOST_ORGANIZATION_NOTE } from "@/services/usageExperience/presentation";

interface Props {
  message: string;
}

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
        {LOST_ORGANIZATION_NOTE}
      </Text>
    </section>
  );
}
