import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { Mail01Icon } from "@hugeicons/core-free-icons";

/** The Expert, in its own words, telling the customer they can go. */
export function LeaveLine() {
  return (
    <div className="flex items-start gap-2.5 rounded-xl bg-surface-muted px-3.5 py-3">
      <Icon
        icon={Mail01Icon}
        size={16}
        tone="muted"
        aria-hidden="true"
        className="mt-0.5 shrink-0"
      />
      <Text variant="body" tone="body">
        You can leave. I&apos;ll email you when it&apos;s ready.
      </Text>
    </div>
  );
}
