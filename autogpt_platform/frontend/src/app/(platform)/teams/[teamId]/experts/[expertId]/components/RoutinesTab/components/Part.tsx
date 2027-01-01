import type { ReactNode, Ref } from "react";

import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";

interface Props {
  title: string;
  /** `field` is as large as the label of a field, among those. */
  size?: "text" | "field";
  /** For one that something on the page leads to, which gives it the focus. */
  ref?: Ref<HTMLElement>;
  children: ReactNode;
}

/** A titled piece of an opened routine, and of the dialogs about one. */
export function Part({ title, size = "text", ref, children }: Props) {
  return (
    <section
      ref={ref}
      {...(ref ? { tabIndex: -1, "aria-label": title } : {})}
      className={cn(
        "flex flex-col gap-1.5",
        // Also after a press with a pointer: else nothing shows when it was in
        // sight already. On a phone the drawer cuts off what stands outside.
        ref &&
          "-my-2 scroll-m-1 rounded-lg py-2 outline-none focus:ring-2 focus:ring-focus max-sm:mx-0.5 max-sm:focus:px-2 sm:-mx-2 sm:px-2",
      )}
    >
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
