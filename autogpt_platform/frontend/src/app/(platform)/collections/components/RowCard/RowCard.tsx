import type { PageButton } from "@/app/api/__generated__/models/pageButton";
import type { PageTableColumn } from "@/app/api/__generated__/models/pageTableColumn";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import type { ReactNode } from "react";
import { FilePicture } from "../CollectionTable/components/FileCell/FilePicture";
import { firstImage } from "../CollectionTable/components/FileCell/helpers";
import { LinkChip } from "../CollectionTable/components/LinkCell/LinkCell";
import { linkedRows, rowText, type TableRow } from "../CollectionTable/helpers";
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
        <FilePicture
          fileRef={picture}
          width={400}
          className="aspect-video w-full rounded-lg object-cover"
          fallback={
            <Text variant="small" tone="secondary" className="break-words">
              {picture.name}
            </Text>
          }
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
                <FieldValue field={field} row={row} />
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

function FieldValue({ field, row }: { field: PageTableColumn; row: TableRow }) {
  const linked = field.type === "link" ? linkedRows(row, field.field) : [];
  if (linked.length) {
    return (
      <span className="flex flex-wrap justify-end gap-1">
        {linked.map((ref) => (
          <LinkChip key={ref.id} linked={ref} target={field.target} />
        ))}
      </span>
    );
  }
  return (
    <Text as="span" variant="small" tabular={field.type === "number"}>
      {rowText(field, row) || "–"}
    </Text>
  );
}
