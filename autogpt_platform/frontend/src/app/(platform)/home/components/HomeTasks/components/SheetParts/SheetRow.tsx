import type { ReactNode } from "react";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";
import type { HomeTaskExpertView } from "../../types";
import { ExpertFace } from "../ExpertByline/ExpertByline";

interface Props {
  expert: HomeTaskExpertView;
  title: string;
  line: string;
  end?: string;
  onOpen?: () => void;
  /** A smaller face and a title that wraps: a list inside a card's pane. */
  dense?: boolean;
}

const ROW_CLASS = "flex w-full min-w-0 items-center gap-3 rounded-xl text-left";

/** A one-line task in a sheet: face, title, its line and when. */
export function SheetRow({ expert, title, line, end, onOpen, dense }: Props) {
  const content = (
    <>
      <ExpertFace expert={expert} size={dense ? 24 : 32} />
      <span className="flex min-w-0 flex-1 flex-col">
        <Text
          as="span"
          variant="body-md"
          weight="medium"
          tone="primary"
          className={dense ? "line-clamp-2 break-words" : "truncate"}
        >
          {title}
        </Text>
        <Text
          as="span"
          variant="body-sm"
          tone="secondary"
          className="line-clamp-2"
        >
          {line}
        </Text>
      </span>
      {end ? (
        <Text
          as="span"
          variant="body-sm"
          tone={dense ? "secondary" : "muted"}
          className="shrink-0"
        >
          {end}
        </Text>
      ) : null}
    </>
  );
  const rowClass = cn(ROW_CLASS, dense ? "px-1 py-2" : "px-1 py-2.5");
  if (!onOpen) return <div className={rowClass}>{content}</div>;
  return (
    <button
      type="button"
      onClick={onOpen}
      className={cn(
        rowClass,
        // A dense row sits on a muted pane, so its hover is a step darker.
        dense ? "hover:bg-surface-hover" : "hover:bg-surface-muted",
        "transition-colors duration-fast focus-visible:ring-2 focus-visible:ring-focus focus-visible:outline-none motion-reduce:transition-none",
      )}
    >
      {content}
    </button>
  );
}

export function SheetSection({
  title,
  children,
}: {
  title: string;
  children: ReactNode;
}) {
  return (
    <section className="flex flex-col">
      <Text
        as="h3"
        variant="body-sm"
        weight="medium"
        tone="muted"
        className="mx-1 mb-1"
      >
        {title}
      </Text>
      <div className="flex flex-col divide-y divide-separator">{children}</div>
    </section>
  );
}
