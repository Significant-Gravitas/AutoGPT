import { Text } from "@/components/atoms/Text/Text";
import type { ExpertTaskPreview } from "../../helpers";

interface Props {
  preview: ExpertTaskPreview;
}

/** A few rows of what was made, like the start of a spreadsheet. */
export function ResultPreview({ preview }: Props) {
  return (
    <div className="rounded-xl bg-surface-muted px-4 py-1.5">
      <table className="w-full table-fixed border-collapse">
        <caption className="sr-only">Preview</caption>
        <tbody>
          {preview.rows.map((row, rowIndex) => (
            <tr
              key={`${rowIndex}-${row[0] ?? ""}`}
              className="border-t border-separator first:border-t-0"
            >
              {row.map((cell, cellIndex) =>
                cellIndex === 0 ? (
                  <th
                    key={cellIndex}
                    scope="row"
                    className="py-2 pr-3 text-left align-top"
                  >
                    <Text
                      as="span"
                      variant="body"
                      weight="medium"
                      tone="primary"
                      className="break-words"
                    >
                      {cell}
                    </Text>
                  </th>
                ) : (
                  <td key={cellIndex} className="py-2 pr-3 align-top last:pr-0">
                    <Text
                      as="span"
                      variant="body"
                      tone="secondary"
                      className="break-words"
                    >
                      {cell}
                    </Text>
                  </td>
                ),
              )}
            </tr>
          ))}
        </tbody>
      </table>
      {preview.more ? (
        <Text variant="small" tone="muted" className="mt-1 mb-1.5">
          {preview.more}
        </Text>
      ) : null}
    </div>
  );
}
