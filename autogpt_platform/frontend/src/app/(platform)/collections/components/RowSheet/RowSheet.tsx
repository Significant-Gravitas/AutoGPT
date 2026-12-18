"use client";

import type { PageButton } from "@/app/api/__generated__/models/pageButton";
import { Link } from "@/components/atoms/Link/Link";
import {
  Sheet,
  SheetContent,
  SheetDescription,
  SheetTitle,
} from "@/components/molecules/Sheet/Sheet";
import type { useRowButtons } from "../RowButtons/useRowButtons";
import { RowView } from "../RowView/RowView";
import { rowHref } from "../RowView/helpers";
import type { useRowSheet } from "./useRowSheet";

interface Props {
  sheet: ReturnType<typeof useRowSheet>;
  buttons?: PageButton[];
  runs?: ReturnType<typeof useRowButtons>;
}

export function RowSheet({ sheet, buttons, runs }: Props) {
  const opened = sheet.opened;
  // The buttons name fields of the collection they came with; a linked row
  // of another collection gets none.
  const own = opened?.collectionID === opened?.origin;
  return (
    <Sheet
      open={opened !== null}
      onOpenChange={(open) => (open ? null : sheet.close())}
    >
      <SheetContent className="w-full overflow-y-auto sm:max-w-xl">
        <SheetTitle className="sr-only">Row</SheetTitle>
        <SheetDescription className="sr-only">
          Its fields, the rows linking to it, its notes and its history.
        </SheetDescription>
        {opened ? (
          <div className="flex flex-col gap-4">
            <Link href={rowHref(opened.collectionID, opened.rowID)}>
              Open as a page
            </Link>
            <RowView
              key={`${opened.collectionID}:${opened.rowID}`}
              collectionID={opened.collectionID}
              rowID={opened.rowID}
              buttons={own ? buttons : undefined}
              runs={own ? runs : undefined}
              onOpenRow={sheet.open}
            />
          </div>
        ) : null}
      </SheetContent>
    </Sheet>
  );
}
