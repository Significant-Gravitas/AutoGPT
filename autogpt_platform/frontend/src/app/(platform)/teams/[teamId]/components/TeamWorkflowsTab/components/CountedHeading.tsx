import { Text } from "@/components/atoms/Text/Text";

interface Props {
  id?: string;
  title: string;
  /** Left out while it isn't known, or is nothing. */
  count: number | null;
}

export function CountedHeading({ id, title, count }: Props) {
  return (
    <div className="flex min-w-0 items-baseline gap-2">
      <Text variant="h5" as="h2" id={id} className="min-w-0 break-words">
        {title}
      </Text>
      {count ? (
        <Text variant="small" as="span" tone="muted">
          {count}
        </Text>
      ) : null}
    </div>
  );
}
