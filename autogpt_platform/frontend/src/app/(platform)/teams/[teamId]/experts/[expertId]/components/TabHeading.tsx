import type { ReactNode } from "react";

import { Text } from "@/components/atoms/Text/Text";

interface Props {
  title: string;
  /** Left out when there is nothing: the box below says so. */
  count?: number;
  line: string;
  /** At its right end. */
  action?: ReactNode;
}

/** Over the white box of a tab. */
export function TabHeading({ title, count, line, action }: Props) {
  return (
    <div className="flex min-h-9 items-center justify-between gap-3 pl-1.5">
      <div className="flex min-w-0 flex-wrap items-baseline gap-x-2">
        <Text as="h2" variant="body-md" weight="medium" tone="primary">
          {title}
        </Text>
        {count ? (
          <Text as="span" variant="small" tone="muted" tabular>
            {count}
          </Text>
        ) : null}
        <Text as="span" variant="small" tone="muted">
          {line}
        </Text>
      </div>
      {action}
    </div>
  );
}
