import { Text } from "@/components/atoms/Text/Text";

interface Props {
  children: string;
}

/** A reason in a calm grey pill: why an idea or a starter is offered, or
 *  when the trial ends. A decision's why-now is plain text under its ask. */
export function WhyNowPill({ children }: Props) {
  return (
    <span
      data-slot="why-now"
      className="inline-flex max-w-full items-center gap-1.5 self-start rounded-pill bg-surface-hover px-3 py-1"
    >
      <Text
        as="span"
        variant="body"
        weight="medium"
        tone="secondary"
        className="min-w-0"
      >
        {children}
      </Text>
    </span>
  );
}
