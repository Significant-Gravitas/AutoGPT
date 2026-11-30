import { Checkbox } from "@/components/atoms/Checkbox/Checkbox";
import { Input } from "@/components/atoms/Input/Input";
import { Link } from "@/components/atoms/Link/Link";
import { Select } from "@/components/atoms/Select/Select";
import { Text } from "@/components/atoms/Text/Text";
import { isKey } from "@/lib/keyboard";
import { cn } from "@/lib/utils";
import { useRef, useState } from "react";
import {
  cellText,
  editText,
  inputType,
  parseInput,
  type TableColumn,
  type TableRow,
} from "../helpers";
import { FileCell } from "./FileCell/FileCell";
import { LinkCell } from "./LinkCell/LinkCell";
import { HeldValue } from "./HeldValue/HeldValue";
import { focusControl, heldOf } from "./HeldValue/helpers";

interface Props {
  column: TableColumn;
  row: TableRow;
  rowLabel: string;
  readOnly: boolean;
  /** Text edits on several lines, as in the row view. */
  multiline?: boolean;
  /** Where a file field uploads an added file, and a read-only table sends the
   * person to choose a held value. */
  collectionID?: string;
  /** The row view puts the marker on the field's label line itself. */
  hideHeld?: boolean;
  onSave(value: unknown): Promise<boolean>;
  onAccept(): Promise<boolean>;
  onKeep(): Promise<boolean>;
}

export function EditableCell({
  column,
  row,
  rowLabel,
  readOnly,
  multiline = false,
  collectionID,
  hideHeld = false,
  onSave,
  onAccept,
  onKeep,
}: Props) {
  const cell = useRef<HTMLDivElement>(null);
  const value = row.values[column.field];
  const label = `${column.field} of ${rowLabel}`;
  const formula = column.formula;
  // A formula refuses every write, so nothing is ever held on it.
  const held = hideHeld || formula ? null : heldOf(column, row);
  const numeric = column.type === "number";
  const marker = held ? (
    <HeldValue
      held={held}
      field={column.field}
      label={label}
      readOnly={readOnly}
      collectionHref={collectionID ? `/collections/${collectionID}` : undefined}
      align={numeric ? "end" : "start"}
      onUse={onAccept}
      onKeep={onKeep}
      onChosen={() => focusControl(cell.current)}
    />
  ) : null;
  return (
    // The marker sits on the value's ragged side, so the aligned edge never moves.
    <div
      ref={cell}
      className={cn("flex items-center gap-1", numeric && "justify-end")}
      title={formula ? `= ${formula}` : undefined}
    >
      {numeric ? marker : null}
      <div
        className={cn(
          "min-w-0",
          (!held || column.type === "select") && "flex-1",
        )}
      >
        {column.type === "file" ? (
          <FileCell
            value={value}
            label={label}
            readOnly={readOnly}
            collectionID={collectionID}
            large={multiline}
            onSave={onSave}
          />
        ) : column.type === "link" ? (
          <LinkCell
            column={column}
            row={row}
            label={label}
            readOnly={readOnly}
            onSave={onSave}
          />
        ) : (
          <CellValue
            column={column}
            value={value}
            label={label}
            readOnly={readOnly || Boolean(formula)}
            multiline={multiline && column.type === "text"}
            onSave={onSave}
          />
        )}
      </div>
      {numeric ? null : marker}
    </div>
  );
}

function CellValue({
  column,
  value,
  label,
  readOnly,
  multiline,
  onSave,
}: {
  column: TableColumn;
  value: unknown;
  label: string;
  readOnly: boolean;
  multiline: boolean;
  onSave(value: unknown): Promise<boolean>;
}) {
  const [draft, setDraft] = useState<string | null>(null);

  if (column.type === "checkbox") {
    return (
      <Checkbox
        aria-label={label}
        checked={value === true}
        disabled={readOnly}
        onCheckedChange={(checked) => onSave(checked === true)}
      />
    );
  }
  if (column.type === "select" && !readOnly) {
    return (
      <Select
        id={`cell-${label}`}
        label={label}
        hideLabel
        size="small"
        wrapperClassName="!mb-0"
        value={typeof value === "string" ? value : ""}
        placeholder="–"
        options={(column.options ?? []).map((o) => ({ value: o, label: o }))}
        onValueChange={(next) => onSave(next)}
      />
    );
  }
  if (draft === null) {
    const text = cellText(column, value);
    const link =
      column.type === "url" && typeof value === "string" ? value : null;
    if (readOnly) {
      return link ? (
        <Link href={link} isExternal>
          {text}
        </Link>
      ) : (
        <Display column={column} text={text} multiline={multiline} />
      );
    }
    return (
      <div className="flex items-center gap-1.5">
        <button
          type="button"
          aria-label={`Edit ${label}`}
          className={cn(
            "min-h-6 w-full cursor-text rounded-md hover:bg-surface-muted",
            column.type === "number" ? "text-right" : "text-left",
          )}
          onClick={() => setDraft(editText(value))}
        >
          <Display column={column} text={text} multiline={multiline} />
        </button>
        {link ? (
          <Link href={link} isExternal>
            Open
          </Link>
        ) : null}
      </div>
    );
  }

  async function commit(text: string) {
    if (await onSave(parseInput(column.type, text))) setDraft(null);
  }

  return (
    <Input
      id={`cell-${label}`}
      label={label}
      hideLabel
      size="small"
      wrapperClassName="!mb-0"
      autoFocus
      type={multiline ? "textarea" : inputType(column.type)}
      rows={multiline ? 4 : undefined}
      value={draft}
      onChange={(e) => setDraft(e.target.value)}
      onBlur={() => commit(draft)}
      onKeyDown={(e) => {
        if (!multiline && isKey(e, "Enter")) commit(draft);
        if (isKey(e, "Escape")) setDraft(null);
      }}
    />
  );
}

function Display({
  column,
  text,
  multiline = false,
}: {
  column: TableColumn;
  text: string;
  multiline?: boolean;
}) {
  if (!text) {
    return (
      <Text as="span" variant="body" tone="secondary">
        –
      </Text>
    );
  }
  return (
    <Text
      as="span"
      variant="body"
      tabular={column.type === "number"}
      className={cn("break-words", multiline && "whitespace-pre-wrap")}
    >
      {text}
    </Text>
  );
}
