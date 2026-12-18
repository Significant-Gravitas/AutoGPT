import { Checkbox } from "@/components/atoms/Checkbox/Checkbox";
import { Input } from "@/components/atoms/Input/Input";
import { Link } from "@/components/atoms/Link/Link";
import { Select } from "@/components/atoms/Select/Select";
import { Text } from "@/components/atoms/Text/Text";
import { isKey } from "@/lib/keyboard";
import { cn } from "@/lib/utils";
import { useRef, useState } from "react";
import { flushSync } from "react-dom";
import {
  cellLink,
  cellText,
  editText,
  fieldValue,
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
  /** *basedOn* is the row version an edit began on. */
  onSave(value: unknown, basedOn?: number): Promise<boolean>;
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
  const value = fieldValue(row, column.field);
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
            revision={row.revision}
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

// The select's "No value" choice; a select item cannot carry an empty value.
const CLEAR = "__clear__";

function CellValue({
  column,
  value,
  revision,
  label,
  readOnly,
  multiline,
  onSave,
}: {
  column: TableColumn;
  value: unknown;
  revision: number;
  label: string;
  readOnly: boolean;
  multiline: boolean;
  onSave(value: unknown, basedOn?: number): Promise<boolean>;
}) {
  const [draft, setDraft] = useState<string | null>(null);
  // The version the person began on: a newer row refetched meanwhile must
  // turn their save into a 409, not quietly overwrite it.
  const [basedOn, setBasedOn] = useState<number | undefined>(revision);
  const editButton = useRef<HTMLButtonElement>(null);
  const saving = useRef(false);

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
    const chosen = typeof value === "string" ? value : "";
    const options = (column.options ?? []).map((o) => ({ value: o, label: o }));
    return (
      <Select
        id={`cell-${label}`}
        label={label}
        hideLabel
        size="small"
        wrapperClassName="!mb-0"
        value={chosen}
        placeholder="–"
        options={
          chosen ? [...options, { value: CLEAR, label: "No value" }] : options
        }
        onValueChange={(next) => onSave(next === CLEAR ? null : next)}
      />
    );
  }
  if (draft === null) {
    const text = cellText(column, value);
    const link = cellLink(column, value);
    if (readOnly) {
      return link ? (
        <Link href={link.href} isExternal={link.external}>
          {text}
        </Link>
      ) : (
        <Display column={column} text={text} multiline={multiline} />
      );
    }
    return (
      <div className="flex items-center gap-1.5">
        <button
          ref={editButton}
          type="button"
          aria-label={`Edit ${label}`}
          className={cn(
            "min-h-6 w-full cursor-text rounded-md hover:bg-surface-muted",
            column.type === "number" ? "text-right" : "text-left",
          )}
          onClick={() => {
            setBasedOn(revision);
            setDraft(editText(value, column));
          }}
        >
          <Display column={column} text={text} multiline={multiline} />
        </button>
        {link ? (
          <Link href={link.href} isExternal={link.external}>
            {link.action}
          </Link>
        ) : null}
      </div>
    );
  }

  // Enter and Escape hand focus back to the cell; Tab has already moved it on.
  function close(refocus: boolean) {
    flushSync(() => setDraft(null));
    if (refocus) editButton.current?.focus();
  }

  async function commit(text: string, refocus = false) {
    // Enter then Tab would send the edit twice, and the second reads as a conflict.
    if (saving.current) return;
    // Saving marks the field as the owner's, so an untouched cell saves nothing.
    if (text.trim() === editText(value, column).trim()) {
      close(refocus);
      return;
    }
    saving.current = true;
    try {
      if (await onSave(parseInput(column.type, text), basedOn)) close(refocus);
      // Refused: the text stays, and saving it again replaces the newer row.
      else setBasedOn(undefined);
    } finally {
      saving.current = false;
    }
  }

  return (
    <Input
      id={`cell-${label}`}
      label={label}
      hideLabel
      size="small"
      wrapperClassName="!mb-0"
      autoFocus
      type={multiline ? "textarea" : inputType(column.type, value)}
      rows={multiline ? 4 : undefined}
      value={draft}
      onChange={(e) => setDraft(e.target.value)}
      onBlur={() => commit(draft)}
      onKeyDown={(e) => {
        // Without this the same Enter, landing on the refocused cell, opens it again.
        if (!multiline && isKey(e, "Enter")) {
          e.preventDefault();
          commit(draft, true);
        }
        if (isKey(e, "Escape")) close(true);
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
