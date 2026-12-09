import { Text } from "@/components/atoms/Text/Text";

interface Props {
  /** The small grey word that leads: "For", "Because". */
  label: string;
  children: string;
  /** Put on the text after the label, so other elements can point to it. */
  textId?: string;
  /** Names the pill for tests and styling hooks: "for-task", "because". */
  slot: string;
}

/** A calm grey pill: a small grey word, then a short line in the primary
 *  tone. "For" and a decision's task, "Because" and why an idea is
 *  offered. */
export function LabelPill({ label, children, textId, slot }: Props) {
  return (
    <span
      data-slot={slot}
      className="inline-flex max-w-full items-baseline gap-1.5 self-start rounded-pill bg-surface-hover px-2.5 py-1"
    >
      <Text as="span" variant="body-sm" tone="secondary" className="shrink-0">
        {label}
      </Text>
      <Text
        as="span"
        id={textId}
        variant="body-sm"
        weight="medium"
        tone="primary"
        className="min-w-0 break-words"
      >
        {children}
      </Text>
    </span>
  );
}
