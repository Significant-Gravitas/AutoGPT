import type { ReactNode } from "react";

import { Text } from "@/components/atoms/Text/Text";

interface Props {
  title: string;
  count?: number;
  sentence?: ReactNode;
}

export function ColumnHeading({ title, count, sentence }: Props) {
  return (
    <div className="flex flex-col gap-0.5">
      <div className="flex items-center gap-2">
        <Text
          as="h2"
          variant="body-md"
          weight="medium"
          tone="primary"
          className="min-w-0 break-words"
        >
          {title}
        </Text>
        {count === undefined ? null : (
          <Text as="span" variant="small" tone="muted" tabular>
            {count}
          </Text>
        )}
      </div>
      {sentence ? (
        <Text variant="small" tone="muted">
          {sentence}
        </Text>
      ) : null}
    </div>
  );
}
