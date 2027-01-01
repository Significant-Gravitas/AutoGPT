import { Text } from "@/components/atoms/Text/Text";
import type { ComponentPropsWithoutRef, ReactNode } from "react";

interface Props extends Omit<ComponentPropsWithoutRef<"button">, "name"> {
  picture: ReactNode;
  name: ReactNode;
  line?: string;
  /** The line is a sentence, to be read whole. */
  wrapsLine?: boolean;
}

/** One row of the list: a picture, a name and a quiet line under it. */
export function PlaceRow({
  picture,
  name,
  line,
  wrapsLine = false,
  ...props
}: Props) {
  return (
    <button
      type="button"
      {...props}
      className="flex w-full items-center gap-3 rounded-lg px-2 py-2 text-left transition-colors outline-none hover:bg-surface-hover focus-visible:bg-surface-hover focus-visible:ring-1 focus-visible:ring-focus focus-visible:ring-inset max-md:min-h-14"
    >
      {picture}
      <span className="flex min-w-0 flex-1 flex-col">
        <Text
          as="span"
          variant="body"
          weight="medium"
          tone="primary"
          className="truncate"
        >
          {name}
        </Text>
        {line ? (
          <Text
            as="span"
            variant="small"
            tone="secondary"
            className={wrapsLine ? undefined : "truncate"}
          >
            {line}
          </Text>
        ) : null}
      </span>
    </button>
  );
}
