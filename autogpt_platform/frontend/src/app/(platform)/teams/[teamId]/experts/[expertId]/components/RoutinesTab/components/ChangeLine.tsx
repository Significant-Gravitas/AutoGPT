import { useEffect, useRef } from "react";

import { Text } from "@/components/atoms/Text/Text";

interface Props {
  line: string;
  /** How often a press led to it: it comes into sight then, with the focus. */
  stops: number;
}

/** In a dialog about a routine: what has become of it since that was opened. */
export function ChangeLine({ line, stops }: Props) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (stops === 0) return;
    ref.current?.scrollIntoView?.({ block: "nearest" });
    // It may be in sight already, so the press has to show something else.
    ref.current?.focus({ preventScroll: true });
  }, [stops]);
  return (
    <div
      ref={ref}
      role="status"
      tabIndex={-1}
      // The dialog cuts off what stands outside.
      className="m-0.5 scroll-m-1 rounded-lg py-1 outline-none focus:px-2 focus:ring-2 focus:ring-focus"
    >
      <Text variant="small" tone="warning">
        {line}
      </Text>
    </div>
  );
}
