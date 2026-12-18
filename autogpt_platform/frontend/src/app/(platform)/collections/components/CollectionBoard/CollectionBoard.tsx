"use client";

import type { PageCollectionBoard } from "@/app/api/__generated__/models/pageCollectionBoard";
import { Select } from "@/components/atoms/Select/Select";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";
import NextLink from "next/link";
import { rowsHref } from "../../rowsHref";
import { rowText } from "../CollectionTable/helpers";
import { RowCard } from "../RowCard/RowCard";
import { RowSheet } from "../RowSheet/RowSheet";
import { useRowSheet } from "../RowSheet/useRowSheet";
import { NO_VALUE, useCollectionBoard } from "./useCollectionBoard";

// Radix refuses "" as a choice, so options go by position and "No value" by a word.
const CLEARED = "none";

interface Props {
  section: PageCollectionBoard;
  canEdit: boolean;
  /** Whether a column's count links to its rows on the collection page. */
  canOpen?: boolean;
  onRunStarted?(libraryAgentID: string, runID: string): void;
}

export function CollectionBoard({
  section,
  canEdit,
  canOpen = false,
  onRunStarted,
}: Props) {
  const board = useCollectionBoard({ section, canEdit, onRunStarted });
  const sheet = useRowSheet();
  const options = section.columns
    .map((column) => column.option)
    .filter((option): option is string => option !== null);

  return (
    <div className="flex gap-3 overflow-x-auto pb-1">
      {section.columns.map((column) => {
        const name = column.option ?? NO_VALUE;
        const href =
          canOpen && column.drill
            ? rowsHref(section.collection_id, column.drill)
            : null;
        return (
          <section
            key={name}
            aria-label={name}
            className={cn(
              "flex min-w-48 flex-1 flex-col gap-2 rounded-2xl bg-surface-muted p-2",
              board.dropTarget === name && "ring-2 ring-focus",
            )}
            onDragOver={(e) => board.onDragOver(e, name)}
            onDragLeave={() => board.onDragLeave(name)}
            onDrop={() => board.onDrop(column.option)}
          >
            <div className="flex items-center justify-between px-1">
              <Text variant="small" weight="medium">
                {name}
              </Text>
              {href ? (
                <NextLink
                  href={href}
                  aria-label={`See the ${column.total} rows in ${name}`}
                  className="rounded-sm hover:underline focus-visible:ring-2 focus-visible:ring-focus focus-visible:outline-none"
                >
                  <Text variant="small" tone="secondary" tabular>
                    {column.total}
                  </Text>
                </NextLink>
              ) : (
                <Text variant="small" tone="secondary" tabular>
                  {column.total}
                </Text>
              )}
            </div>
            {column.rows.map((row) => (
              <div
                key={row.id}
                draggable={!board.readOnly}
                onDragStart={() => board.onDragStart(row.id)}
                onDragEnd={board.onDragEnd}
                className={cn(!board.readOnly && "cursor-grab")}
              >
                <RowCard
                  row={row}
                  title={section.card_title}
                  fields={section.card_fields}
                  image={section.image_field}
                  buttons={section.buttons ?? []}
                  actions={board.buttons}
                  canRun={canEdit}
                  onOpen={
                    board.readOnly
                      ? undefined
                      : () => sheet.open(section.collection_id, row.id)
                  }
                  footer={
                    board.readOnly ? null : (
                      <Select
                        id={`move-${row.id}`}
                        label={`Move ${rowText(section.card_title, row) || "card"}`}
                        hideLabel
                        size="small"
                        wrapperClassName="!mb-0"
                        value={choiceOf(options, column.option)}
                        options={[
                          ...options.map((o, i) => ({
                            value: String(i),
                            label: o,
                          })),
                          { value: CLEARED, label: NO_VALUE },
                        ]}
                        onValueChange={(next) =>
                          board.move(
                            row,
                            next === CLEARED ? null : options[Number(next)],
                          )
                        }
                      />
                    )
                  }
                />
              </div>
            ))}
            {column.total > column.rows.length ? (
              <div className="px-1">
                {href ? (
                  <NextLink
                    href={href}
                    className="rounded-sm hover:underline focus-visible:ring-2 focus-visible:ring-focus focus-visible:outline-none"
                  >
                    <Text variant="small" tone="secondary">
                      See all {column.total}
                    </Text>
                  </NextLink>
                ) : (
                  <Text variant="small" tone="secondary">
                    {column.total - column.rows.length} more
                  </Text>
                )}
              </div>
            ) : null}
          </section>
        );
      })}
      {board.readOnly ? null : (
        <RowSheet
          sheet={sheet}
          buttons={section.buttons ?? []}
          runs={board.buttons}
        />
      )}
    </div>
  );
}

function choiceOf(options: string[], option: string | null) {
  return option === null ? CLEARED : String(options.indexOf(option));
}
