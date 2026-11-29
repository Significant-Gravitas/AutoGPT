import type { PageButton } from "@/app/api/__generated__/models/pageButton";
import type { PageTableColumn } from "@/app/api/__generated__/models/pageTableColumn";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import type { ReactNode } from "react";
import {
  firstImage,
  pictureURL,
} from "../CollectionTable/components/FileCell/helpers";
import { rowText, type TableRow } from "../CollectionTable/helpers";
import { RowButtons } from "../RowButtons/RowButtons";
import type { useRowButtons } from "../RowButtons/useRowButtons";

interface Props {
  row: TableRow;
  title: PageTableColumn;
  fields: PageTableColumn[];
  /** A file field whose first image is the card's picture. */
  image?: string | null;
  buttons: PageButton[];
  actions: ReturnType<typeof useRowButtons>;
  canRun: boolean;
  footer?: ReactNode;
  /** Absent where the row cannot be opened, as in a chat preview. */
  onOpen?(): void;
}

export function RowCard({
  row,
  title,
  fields,
  image,
  buttons,
  actions,
  canRun,
  footer,
  onOpen,
}: Props) {
  const heading = rowText(title, row) || "Untitled";
  const picture = image ? firstImage(row.values[image]) : null;
  return (
    <div className="flex flex-col gap-2 rounded-xl bg-surface p-3 smooth-shadow-ring-sm">
      {picture ? (
        // eslint-disable-next-line @next/next/no-img-element -- the preview route sizes the picture
        <img
          src={pictureURL(picture, 400)}
          alt={picture.name}
          loading="lazy"
          className="aspect-video w-full rounded-lg object-cover"
        />
      ) : null}
      {onOpen ? (
        <Button
          size="inline"
          variant="link"
          className="self-start break-words"
          aria-label={`Open ${heading}`}
          onClick={onOpen}
        >
          {heading}
        </Button>
      ) : (
        <Text variant="body" weight="medium" className="break-words">
          {heading}
        </Text>
      )}
      {fields.length ? (
        <dl className="flex flex-col gap-0.5">
          {fields.map((field) => (
            <div key={field.field} className="flex justify-between gap-3">
              <dt>
                <Text as="span" variant="small" tone="secondary">
                  {field.field}
                </Text>
              </dt>
              <dd>
                <Text
                  as="span"
                  variant="small"
                  tabular={field.type === "number"}
                >
                  {rowText(field, row) || "–"}
                </Text>
              </dd>
            </div>
          ))}
        </dl>
      ) : null}
      {canRun ? (
        <RowButtons
          buttons={buttons}
          row={row}
          rowLabel={heading}
          actions={actions}
        />
      ) : null}
      {footer}
    </div>
  );
}
