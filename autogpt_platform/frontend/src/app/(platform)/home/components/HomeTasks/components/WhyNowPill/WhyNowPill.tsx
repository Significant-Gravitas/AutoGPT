import { Clock01Icon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";

interface Props {
  children: string;
  /** `calm` is the grey pill of an idea or a starter: a reason, not a wait. */
  variant?: "waiting" | "calm";
}

const PILL_CLASS = {
  waiting: "bg-warning-surface ring-1 ring-warning-border ring-inset pl-2 pr-3",
  calm: "bg-surface-hover px-3",
} as const;

/** Why this card is here now: "Waiting since yesterday". */
export function WhyNowPill({ children, variant = "waiting" }: Props) {
  return (
    <span
      data-slot="why-now"
      className={cn(
        "inline-flex max-w-full items-center gap-1.5 self-start rounded-pill py-1",
        PILL_CLASS[variant],
      )}
    >
      {variant === "waiting" ? (
        <Icon icon={Clock01Icon} size={14} tone="warning" aria-hidden />
      ) : null}
      <Text
        as="span"
        variant="body"
        weight="medium"
        tone={variant === "waiting" ? "warning" : "secondary"}
        className="min-w-0"
      >
        {children}
      </Text>
    </span>
  );
}
