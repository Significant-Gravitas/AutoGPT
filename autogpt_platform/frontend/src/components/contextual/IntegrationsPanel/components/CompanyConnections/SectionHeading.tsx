import type { ReactNode } from "react";

import { Text } from "@/components/atoms/Text/Text";

interface Props {
  title: string;
  count: number | null;
  sentence: string;
  /** At the end of the line, under it on a phone. */
  children?: ReactNode;
}

export function SectionHeading({ title, count, sentence, children }: Props) {
  return (
    <div className="flex flex-col items-start gap-3 sm:flex-row sm:items-center sm:justify-between">
      <div className="flex flex-wrap items-baseline gap-x-2">
        <Text as="h2" variant="body" weight="medium" tone="primary">
          {title}
        </Text>
        {count ? (
          <Text as="span" variant="small" tone="muted" tabular>
            {count}
          </Text>
        ) : null}
        <Text as="span" variant="small" tone="muted">
          {sentence}
        </Text>
      </div>
      {children}
    </div>
  );
}
