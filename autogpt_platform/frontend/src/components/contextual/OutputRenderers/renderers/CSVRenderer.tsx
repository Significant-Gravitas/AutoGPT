import { ArrowDown02Icon, ArrowUp02Icon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { cn } from "@/lib/utils";
import React, { useMemo, useState } from "react";
import {
  OutputRenderer,
  OutputMetadata,
  DownloadContent,
  CopyContent,
} from "../types";

function normalizeMime(mime?: string): string | undefined {
  return mime?.toLowerCase().split(";")[0]?.trim();
}

function getDelimiter(metadata?: OutputMetadata): "," | "\t" {
  if (
    normalizeMime(metadata?.mimeType) === "text/tab-separated-values" ||
    metadata?.filename?.toLowerCase().endsWith(".tsv")
  ) {
    return "\t";
  }

  return ",";
}

function getDelimitedMimeType(metadata?: OutputMetadata): string {
  return getDelimiter(metadata) === "\t"
    ? "text/tab-separated-values"
    : "text/csv";
}

function getDelimitedFallbackFilename(metadata?: OutputMetadata): string {
  return getDelimiter(metadata) === "\t" ? "data.tsv" : "data.csv";
}

function parseDelimitedText(
  text: string,
  delimiter: "," | "\t",
): { headers: string[]; rows: string[][] } {
  const normalized = text
    .replace(/\r\n?/g, "\n")
    .replace(/^\ufeff/, "")
    .trim();
  if (normalized.length === 0) return { headers: [], rows: [] };

  // Character-by-character parse so embedded newlines inside "quoted" cells
  // (allowed by RFC 4180) don't break the row split.
  const rows: string[][] = [];
  let current = "";
  let row: string[] = [];
  let inQuotes = false;
  for (let i = 0; i < normalized.length; i++) {
    const ch = normalized[i];
    if (inQuotes) {
      if (ch === '"' && normalized[i + 1] === '"') {
        current += '"';
        i++;
      } else if (ch === '"') {
        inQuotes = false;
      } else {
        current += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === delimiter) {
      row.push(current);
      current = "";
    } else if (ch === "\n") {
      row.push(current);
      rows.push(row);
      row = [];
      current = "";
    } else {
      current += ch;
    }
  }
  row.push(current);
  rows.push(row);

  const headers = rows[0] ?? [];
  return { headers, rows: rows.slice(1) };
}

function CSVTable({
  value,
  delimiter,
}: {
  value: string;
  delimiter: "," | "\t";
}) {
  const { headers, rows } = useMemo(
    () => parseDelimitedText(value, delimiter),
    [delimiter, value],
  );
  const [sortCol, setSortCol] = useState<number | null>(null);
  const [sortAsc, setSortAsc] = useState(true);
  // Which way the table has been scrolled, so the pinned header and column
  // cast a shadow only over what has slid under them.
  const [scrolled, setScrolled] = useState({ x: false, y: false });

  function handleScroll(event: React.UIEvent<HTMLDivElement>) {
    const x = event.currentTarget.scrollLeft > 0;
    const y = event.currentTarget.scrollTop > 0;
    if (x !== scrolled.x || y !== scrolled.y) setScrolled({ x, y });
  }

  const sortedRows = useMemo(() => {
    if (sortCol === null) return rows;
    return [...rows].sort((a, b) => {
      const aVal = a[sortCol] ?? "";
      const bVal = b[sortCol] ?? "";
      const aNum = parseFloat(aVal);
      const bNum = parseFloat(bVal);
      if (!isNaN(aNum) && !isNaN(bNum)) {
        return sortAsc ? aNum - bNum : bNum - aNum;
      }
      return sortAsc ? aVal.localeCompare(bVal) : bVal.localeCompare(aVal);
    });
  }, [rows, sortCol, sortAsc]);

  function handleSort(col: number) {
    if (sortCol === col) {
      setSortAsc(!sortAsc);
    } else {
      setSortCol(col);
      setSortAsc(true);
    }
  }

  if (headers.length === 0) {
    return <p className="p-4 text-body text-foreground-tertiary">Empty CSV</p>;
  }

  // A column of numbers reads down its right edge, so the digits line up.
  const isNumeric = headers.map((_, col) => isNumericColumn(rows, col));

  return (
    // Scrolls both ways itself, which is what lets the header row and the
    // first columns stay put; it only scrolls down where its parent has a
    // height to fill.
    <div
      onScroll={handleScroll}
      className="scrollbar-thin max-h-full scrollbar-thumb-surface-active scrollbar-track-transparent overflow-auto"
    >
      <table className="w-full border-separate border-spacing-0 text-body-sm">
        <thead>
          <tr>
            <th
              aria-label="Row"
              className={cn(
                "sticky top-0 left-0 z-sticky w-10 min-w-10 border-b border-border-base bg-surface-muted",
                HEADER_SHADOW,
                scrolled.y && "after:opacity-100",
              )}
            />
            {headers.map((header, i) => (
              <th
                key={i}
                aria-sort={
                  sortCol !== i ? "none" : sortAsc ? "ascending" : "descending"
                }
                className={cn(
                  "sticky top-0 border-b border-border-base bg-surface-muted p-0 font-medium whitespace-nowrap text-foreground-subtle",
                  HEADER_SHADOW,
                  scrolled.y && "after:opacity-100",
                  i === 0
                    ? cn(
                        "left-10 z-sticky border-r border-r-separator",
                        COLUMN_SHADOW,
                        scrolled.x && "before:opacity-100",
                      )
                    : "z-raised",
                )}
              >
                <button
                  type="button"
                  className={cn(
                    "flex w-full cursor-pointer items-center gap-1 px-3 py-2 transition-colors duration-fast ease-out select-none hover:text-foreground-base focus-visible:ring-2 focus-visible:ring-focus focus-visible:outline-none focus-visible:ring-inset",
                    isNumeric[i] && "justify-end",
                  )}
                  onClick={() => handleSort(i)}
                >
                  {header}
                  {sortCol === i && (
                    <Icon
                      icon={sortAsc ? ArrowUp02Icon : ArrowDown02Icon}
                      size={12}
                    />
                  )}
                </button>
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {sortedRows.map((row, rowIdx) => (
            <tr key={rowIdx} className="group">
              <td className="sticky left-0 z-raised w-10 min-w-10 border-b border-separator bg-surface px-2 py-1.5 text-right text-caption text-foreground-tertiary tabular-nums transition-colors duration-fast ease-out group-hover:bg-surface-muted">
                {rowIdx + 1}
              </td>
              {row.map((cell, cellIdx) => (
                <td
                  key={cellIdx}
                  title={cell}
                  className={cn(
                    "border-b border-separator px-3 py-1.5 whitespace-nowrap transition-colors duration-fast ease-out group-hover:bg-surface-muted",
                    cellIdx === 0
                      ? cn(
                          "sticky left-10 z-raised border-r border-r-separator bg-surface font-medium text-foreground-base",
                          COLUMN_SHADOW,
                          scrolled.x && "before:opacity-100",
                        )
                      : "text-foreground-secondary",
                    isNumeric[cellIdx] && "text-right tabular-nums",
                  )}
                >
                  {/* Cut here, not on the cell, which would clip the pinned
                      column's shadow with it. */}
                  <span className="block max-w-xs truncate">{cell}</span>
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

// The shadows of what is pinned: a short fade past its edge, there only once
// something has scrolled under it.
const HEADER_SHADOW =
  "after:pointer-events-none after:absolute after:inset-x-0 after:top-full after:h-2 after:bg-gradient-to-b after:from-foreground-base/10 after:to-transparent after:opacity-0 after:transition-opacity after:duration-fast after:ease-out";
const COLUMN_SHADOW =
  "before:pointer-events-none before:absolute before:inset-y-0 before:left-full before:w-2 before:bg-gradient-to-r before:from-foreground-base/10 before:to-transparent before:opacity-0 before:transition-opacity before:duration-fast before:ease-out";

const NUMBER = /^[-+]?[$€£₹]?\d[\d,]*(\.\d+)?%?$/;

/** True when every filled cell of the column is a number (plain, with
 *  thousands separators, a currency sign or a percent). */
function isNumericColumn(rows: string[][], col: number) {
  const filled = rows
    .map((row) => (row[col] ?? "").trim())
    .filter((cell) => cell !== "");
  return filled.length > 0 && filled.every((cell) => NUMBER.test(cell));
}

function canRenderCSV(value: unknown, metadata?: OutputMetadata): boolean {
  if (typeof value !== "string") return false;
  const mime = normalizeMime(metadata?.mimeType);
  if (mime === "text/csv" || mime === "text/tab-separated-values") {
    return true;
  }
  if (metadata?.filename?.toLowerCase().endsWith(".csv")) return true;
  if (metadata?.filename?.toLowerCase().endsWith(".tsv")) return true;
  return false;
}

function renderCSV(value: unknown, metadata?: OutputMetadata): React.ReactNode {
  return <CSVTable value={String(value)} delimiter={getDelimiter(metadata)} />;
}

function getCopyContentCSV(
  value: unknown,
  _metadata?: OutputMetadata,
): CopyContent | null {
  const text = String(value);
  return { mimeType: "text/plain", data: text, fallbackText: text };
}

function getDownloadContentCSV(
  value: unknown,
  metadata?: OutputMetadata,
): DownloadContent | null {
  const text = String(value);
  const mimeType = getDelimitedMimeType(metadata);
  return {
    data: new Blob([text], { type: mimeType }),
    filename: metadata?.filename || getDelimitedFallbackFilename(metadata),
    mimeType,
  };
}

export const csvRenderer: OutputRenderer = {
  name: "CSVRenderer",
  priority: 38,
  canRender: canRenderCSV,
  render: renderCSV,
  getCopyContent: getCopyContentCSV,
  getDownloadContent: getDownloadContentCSV,
  isConcatenable: () => false,
};
