import { Text } from "@/components/atoms/Text/Text";

interface Props {
  title: string;
  count?: number;
  line: string;
}

/** Over the white box of a tab. */
export function TabHeading({ title, count, line }: Props) {
  return (
    <div className="flex min-h-9 flex-wrap items-baseline gap-x-2 px-1.5">
      <Text as="h2" variant="body-md" weight="medium" tone="primary">
        {title}
      </Text>
      {count === undefined ? null : (
        <Text as="span" variant="small" tone="muted" tabular>
          {count}
        </Text>
      )}
      <Text as="span" variant="small" tone="muted">
        {line}
      </Text>
    </div>
  );
}
