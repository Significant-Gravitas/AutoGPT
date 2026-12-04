import { Text } from "@/components/atoms/Text/Text";
import type { ExpertTaskPreview } from "../../helpers";

interface Props {
  preview: ExpertTaskPreview;
}

/** A few rows of what was made, like the start of a spreadsheet. Columns
 *  when the card is wide; on a phone each row's other cells sit under its
 *  name. */
export function ResultPreview({ preview }: Props) {
  return (
    <div className="@container rounded-xl bg-surface-muted px-4 py-1.5">
      <ul aria-label="Preview" className="flex flex-col">
        {preview.rows.map((row, rowIndex) => {
          const [name, ...rest] = row;
          return (
            <li
              key={`${rowIndex}-${name ?? ""}`}
              className="flex flex-col gap-x-3 border-t border-separator py-2 first:border-t-0 @md:flex-row"
            >
              <Text
                as="span"
                variant="body"
                weight="medium"
                tone="primary"
                className="break-words @md:w-2/5 @md:shrink-0"
              >
                {name}
              </Text>
              <span className="flex flex-wrap gap-x-3 @md:contents">
                {rest.map((cell, cellIndex) => (
                  <Text
                    key={cellIndex}
                    as="span"
                    variant="body"
                    tone="secondary"
                    className="min-w-0 break-words @md:flex-1"
                  >
                    {cell}
                  </Text>
                ))}
              </span>
            </li>
          );
        })}
      </ul>
      {preview.more ? (
        <Text variant="small" tone="muted" className="mt-1 mb-1.5">
          {preview.more}
        </Text>
      ) : null}
    </div>
  );
}
