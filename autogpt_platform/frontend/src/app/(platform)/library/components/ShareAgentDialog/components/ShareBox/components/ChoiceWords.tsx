import { Text } from "@/components/atoms/Text/Text";

interface Props {
  title: string;
  line: string;
}

/** What a `TeamChoice` says: the choice, and a grey line on what it means. */
export function ChoiceWords({ title, line }: Props) {
  return (
    <span className="flex min-w-0 flex-1 flex-col">
      <Text as="span" variant="body" weight="medium" className="break-words">
        {title}
      </Text>
      <Text as="span" variant="small" tone="muted">
        {line}
      </Text>
    </span>
  );
}
