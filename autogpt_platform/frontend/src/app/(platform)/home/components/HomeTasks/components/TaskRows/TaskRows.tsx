import type { ReactNode } from "react";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";
import type { HomeTaskExpertView } from "../../types";
import { ExpertFace } from "../ExpertByline/ExpertByline";

/** One surface card of task rows, a hairline between each. */
export function TaskRowList({ children }: { children: ReactNode }) {
  return (
    <div className="rounded-3xl bg-surface px-1.5 py-1 smooth-shadow-ring-sm">
      <ul className="divide-y divide-separator">{children}</ul>
    </div>
  );
}

interface Props {
  expert: HomeTaskExpertView;
  title: string;
  line: string;
  /** Names the row's title, for what sits at its end (a meter). */
  titleId: string;
  /** At the end of the row: progress, or the next run. */
  end?: ReactNode;
  /** Below 580 px of Home's width the end goes under the words, as wide
   *  as them, and the title holds to two lines (In motion's meter). */
  endUnder?: boolean;
  /** The whole row opens the task's chat at its card. */
  onOpen?: () => void;
}

/** A task as a row: the Expert's face, the title, one plain line, and what
 *  sits at the end. The button covers the row, so a press anywhere on it
 *  opens the task, while the end keeps its own role (a progress bar). */
export function TaskRow({
  expert,
  title,
  line,
  titleId,
  end,
  endUnder = false,
  onOpen,
}: Props) {
  const words = (
    <>
      <Text
        id={titleId}
        as="span"
        variant="body-md"
        weight="medium"
        tone="primary"
        className={cn(
          "block break-words",
          endUnder && "line-clamp-2 @min-[580px]:line-clamp-none",
        )}
      >
        {title}
      </Text>
      <Text
        as="span"
        variant="body-sm"
        tone="secondary"
        className="block break-words"
      >
        {line}
      </Text>
    </>
  );
  // The hairline sits on the row; the hover fill is rounded inside it, so
  // the line stays straight.
  return (
    <li>
      <div
        className={cn(
          "relative my-0.5 items-center rounded-2xl px-3.5 py-2.5 transition-colors duration-fast hover:bg-surface-muted motion-reduce:transition-none",
          endUnder
            ? "grid grid-cols-[auto_minmax(0,1fr)] gap-x-3 gap-y-2 @min-[580px]:grid-cols-[auto_minmax(0,1fr)_auto] @min-[580px]:gap-x-4"
            : "flex gap-3 @min-[580px]:gap-4",
        )}
      >
        <ExpertFace expert={expert} size={36} />
        <div className="min-w-0 flex-1">
          {onOpen ? (
            <button
              type="button"
              onClick={onOpen}
              className="block w-full text-left after:absolute after:inset-0 after:rounded-2xl focus-visible:outline-none focus-visible:after:ring-2 focus-visible:after:ring-focus focus-visible:after:ring-inset"
            >
              {words}
            </button>
          ) : (
            words
          )}
        </div>
        {endUnder && end ? (
          <div className="col-start-2 @min-[580px]:col-start-3">{end}</div>
        ) : (
          end
        )}
      </div>
    </li>
  );
}
