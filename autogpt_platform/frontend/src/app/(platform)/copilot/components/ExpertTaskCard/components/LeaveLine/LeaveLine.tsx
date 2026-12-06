import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { Mail01Icon } from "@hugeicons/core-free-icons";

interface Props {
  /** The finished task's email can reach them (Alerts on, address
   *  verified); otherwise the result waits on Home. */
  emailOn: boolean;
}

/** Telling the customer they can go, and where the result will be. The
 *  email comes from Otto, so it is not the Expert's promise. */
export function LeaveLine({ emailOn }: Props) {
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
        {emailOn
          ? "You can leave. You'll get an email when it's ready."
          : "You can leave. It'll be on Home when it's ready."}
      </Text>
    </div>
  );
}
