import { useId } from "react";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import type { HomeTaskExpertView } from "../../types";
import { SheetRow } from "../SheetParts/SheetRow";

interface Row {
  id: string;
  expert: HomeTaskExpertView;
  title: string;
  line: string;
  when?: string;
}

interface Props<T extends Row> {
  title: string;
  rows: T[];
  /** Each row opens its task's card in the chat. */
  onOpen: (row: T) => void;
  /** "See all 25 finished tasks", when the card shows only some. */
  seeAll?: string | null;
  /** Handed the button pressed, so focus can go back to it. */
  onSeeAll?: (from: HTMLElement) => void;
}

/** One list of the receipt's work pane: "What the team finished", "Runs
 *  on its own from now on". A named region, so a screen reader can jump
 *  to it. */
export function ReceiptSection<T extends Row>({
  title,
  rows,
  onOpen,
  seeAll,
  onSeeAll,
}: Props<T>) {
  const titleId = useId();
  if (!rows.length) return null;
  return (
    <div className="flex flex-col gap-1">
      <section aria-labelledby={titleId} className="flex flex-col gap-1">
        <Text
          id={titleId}
          as="h3"
          variant="body-sm"
          weight="medium"
          tone="secondary"
        >
          {title}
        </Text>
        <div className="-mx-2 flex flex-col divide-y divide-separator">
          {rows.map((row) => (
            <SheetRow
              key={row.id}
              expert={row.expert}
              title={row.title}
              line={row.line}
              end={row.when}
              onOpen={() => onOpen(row)}
              dense
              namesExpert
            />
          ))}
        </div>
      </section>
      {seeAll && onSeeAll ? (
        <Button
          variant="ghost"
          size="small"
          tone="body"
          className="self-start"
          onClick={(event) => onSeeAll(event.currentTarget)}
        >
          {seeAll}
        </Button>
      ) : null}
    </div>
  );
}
