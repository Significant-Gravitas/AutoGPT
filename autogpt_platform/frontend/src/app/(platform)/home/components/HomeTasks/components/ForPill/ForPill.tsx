import { Text } from "@/components/atoms/Text/Text";

interface Props {
  /** The title of the task the card's decision is for. */
  title: string;
  /** Put on the title, so the card's buttons can be described by it. */
  titleId: string;
}

/** Which task a decision is for: "For" and the task's title, in the calm
 *  grey pill an idea's reason uses. */
export function ForPill({ title, titleId }: Props) {
  return (
    <span
      data-slot="for-task"
      className="inline-flex max-w-full items-baseline gap-1.5 self-start rounded-pill bg-surface-hover px-2.5 py-1"
    >
      <Text as="span" variant="body-sm" tone="secondary" className="shrink-0">
        For
      </Text>
      <Text
        as="span"
        id={titleId}
        variant="body-sm"
        weight="medium"
        tone="primary"
        className="min-w-0 break-words"
      >
        {title}
      </Text>
    </span>
  );
}
