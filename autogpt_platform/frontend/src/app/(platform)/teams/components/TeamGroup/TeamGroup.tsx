import type { ReactNode } from "react";

import { Text } from "@/components/atoms/Text/Text";

interface Props {
  title: string;
  count: number;
  hint?: string;
  children: ReactNode;
}

/** One group of the list: its heading, its count and its rows. */
export function TeamGroup({ title, count, hint, children }: Props) {
  return (
    <section aria-label={title} className="flex flex-col gap-2">
      <div className="flex flex-col gap-0.5 px-1">
        <div className="flex items-baseline gap-2">
          <Text variant="body" weight="medium" as="h2">
            {title}
          </Text>
          <Text variant="small" tone="muted" tabular>
            {count}
          </Text>
        </div>
        {hint ? (
          <Text variant="small" tone="secondary">
            {hint}
          </Text>
        ) : null}
      </div>
      <ul className="divide-y divide-separator overflow-hidden rounded-lg border border-separator bg-surface">
        {children}
      </ul>
    </section>
  );
}
