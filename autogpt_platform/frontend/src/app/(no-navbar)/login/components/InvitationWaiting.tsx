import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { Mail01Icon } from "@hugeicons/core-free-icons";

export function InvitationWaiting() {
  return (
    <div className="mb-5 flex items-start gap-3 rounded-lg border border-border-base bg-surface-muted p-3.5">
      <span className="flex size-9 shrink-0 items-center justify-center rounded-full bg-accent-surface">
        <Icon icon={Mail01Icon} size={18} tone="brand" />
      </span>
      <Text variant="body" tone="secondary" className="min-w-0">
        <Text as="span" variant="body" weight="medium">
          An invitation is waiting.
        </Text>{" "}
        Sign in with the address it was sent to and you&apos;ll go straight back
        to it.
      </Text>
    </div>
  );
}
