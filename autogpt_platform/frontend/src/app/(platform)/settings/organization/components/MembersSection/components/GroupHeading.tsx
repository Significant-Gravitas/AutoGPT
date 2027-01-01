import { Text } from "@/components/atoms/Text/Text";

interface Props {
  title?: string;
  withColumns?: boolean;
}

// A group's name over its rows; the members' also names ListRow's columns.
export function GroupHeading({ title, withColumns = false }: Props) {
  return (
    <div className="flex items-center lg:grid lg:grid-cols-[minmax(0,1fr)_10.75rem_8.75rem_1rem] lg:gap-x-3">
      {title ? (
        <Text variant="small" as="h3" weight="medium" tone="secondary">
          {title}
        </Text>
      ) : (
        // Holds the names' column.
        <span />
      )}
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
