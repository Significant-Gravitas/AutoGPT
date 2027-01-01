import type { ReactNode } from "react";

import { Text } from "@/components/atoms/Text/Text";

interface Props {
  children: ReactNode;
}

/** One plain sentence where the teams to add would be. */
export function PlainNote({ children }: Props) {
  return (
    <div className="rounded-2xl bg-surface-muted p-3">
      <Text variant="small" tone="secondary" className="break-words">
        {children}
      </Text>
    </div>
  );
}
