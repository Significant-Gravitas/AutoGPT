import { Text } from "@/components/atoms/Text/Text";

interface Props {
  title?: string;
  withColumns?: boolean;
}

// A group's name over its rows; the members' also names ListRow's columns.
export function GroupHeading({ title, withColumns = false }: Props) {
  return (
    <div className="flex items-center lg:grid lg:grid-cols-[minmax(0,1fr)_13.25rem_8.75rem_4.5rem] lg:gap-x-3">
      <Text variant="small" as="h3" weight="medium" tone="secondary">
        {title}
      </Text>
      {withColumns ? (
        <>
          <Text
            variant="small"
            as="span"
            tone="muted"
            className="hidden lg:block"
          >
            Role
          </Text>
          <Text
            variant="small"
            as="span"
            tone="muted"
            className="hidden lg:block"
          >
            Joined
          </Text>
        </>
      ) : null}
    </div>
  );
}
