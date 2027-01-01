import type { ReactNode } from "react";

import { Text } from "@/components/atoms/Text/Text";

interface Props {
  children: ReactNode;
}

export function BoxLabel({ children }: Props) {
  return (
    <Text variant="small" weight="medium" tone="secondary" as="h3">
      {children}
    </Text>
  );
}
