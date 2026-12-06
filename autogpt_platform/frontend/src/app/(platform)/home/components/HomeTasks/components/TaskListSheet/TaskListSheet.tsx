import {
  Sheet,
  SheetContent,
  SheetDescription,
  SheetTitle,
} from "@/components/molecules/Sheet/Sheet";
import { Text } from "@/components/atoms/Text/Text";
import type { HomeTaskExpertView } from "../../types";
import { useSheetSide } from "../../useSheetSide";
import { SheetRow } from "../SheetParts/SheetRow";

interface Row {
  id: string;
  expert: HomeTaskExpertView;
  title: string;
  line: string;
  when?: string;
}

interface Props<T extends Row> {
  isOpen: boolean;
  onOpenChange: (open: boolean) => void;
  title: string;
  /** Read to screen readers when the sheet opens. */
  description: string;
  /** Shown under the title when the list needs saying what it is. */
  note?: string;
  /** Said when the list is empty. */
  empty: string;
  rows: T[];
  onOpenRow?: (row: T) => void;
  /** Where focus goes once the sheet has closed. */
  onCloseAutoFocus?: (event: Event) => void;
}

/** A list of tasks one click from Home: finished work, or what runs on a
 *  schedule. Each row is a task's face, title, its line and when. */
export function TaskListSheet<T extends Row>({
  isOpen,
  onOpenChange,
  title,
  description,
  empty,
  note,
  rows,
  onOpenRow,
  onCloseAutoFocus,
}: Props<T>) {
  const sheet = useSheetSide();
  return (
    <Sheet open={isOpen} onOpenChange={onOpenChange}>
      <SheetContent
        side={sheet.side}
        motion="still"
        onCloseAutoFocus={onCloseAutoFocus}
        className={
          sheet.isPhone
            ? "flex max-h-[85dvh] w-full flex-col"
            : "flex w-full flex-col sm:max-w-[28.75rem]"
        }
      >
        <div className="pr-8">
          <SheetTitle>{title}</SheetTitle>
          <SheetDescription className={note ? undefined : "sr-only"}>
            {note ?? description}
          </SheetDescription>
        </div>
        {/* Rows reach 10 px past the sheet's edge, so their words line up
            with the title. */}
        <div className="-mx-3 flex min-h-0 flex-1 flex-col divide-y divide-separator overflow-y-auto px-0.5">
          {rows.length ? (
            rows.map((row) => (
              <SheetRow
                key={row.id}
                expert={row.expert}
                title={row.title}
                line={row.line}
                end={row.when}
                onOpen={onOpenRow ? () => onOpenRow(row) : undefined}
                namesExpert
              />
            ))
          ) : (
            <Text variant="body-md" tone="secondary" className="mx-2.5 my-2">
              {empty}
            </Text>
          )}
        </div>
      </SheetContent>
    </Sheet>
  );
}
