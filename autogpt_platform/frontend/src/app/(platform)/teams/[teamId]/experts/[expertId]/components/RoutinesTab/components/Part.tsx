import type { ReactNode } from "react";

import { Text } from "@/components/atoms/Text/Text";

interface Props {
  title: string;
  /** `field` is as large as the label of a field, among those. */
  size?: "text" | "field";
  children: ReactNode;
}

/** A titled piece of an opened routine, and of the dialogs about one. */
export function Part({ title, size = "text", children }: Props) {
  return (
    <section className="flex flex-col gap-1.5">
      <Text
        as="h3"
        variant={size === "field" ? "large" : "body"}
        weight="medium"
        tone="primary"
      >
        {title}
      </Text>
      {children}
    </section>
  );
}
