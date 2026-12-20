import type { FieldType } from "@/app/api/__generated__/models/fieldType";
import type { ImportPreview } from "@/app/api/__generated__/models/importPreview";
import { Select } from "@/components/atoms/Select/Select";
import { Text } from "@/components/atoms/Text/Text";
import { TYPE_LABELS } from "../../../[id]/components/FieldsPanel/FieldsPanel";
import { IMPORT_TYPES } from "../helpers";

interface Props {
  preview: ImportPreview;
  typeOf(column: string, guessed: FieldType): FieldType;
  setType(column: string, type: FieldType): void;
}

export function PreviewTable({ preview, typeOf, setType }: Props) {
  return (
    <div className="relative max-h-80 overflow-auto rounded-xl bg-surface smooth-shadow-ring-sm">
      <table className="w-full border-collapse text-left">
        <thead className="sticky top-0 z-sticky bg-surface-muted">
          <tr>
            {preview.columns.map((column, index) => (
              <th
                key={column.name}
                scope="col"
                className="min-w-36 px-3 py-2 align-top"
              >
                <Text variant="small" weight="medium" className="break-words">
                  {column.name}
                </Text>
                {column.field ? (
                  <Text variant="small" tone="secondary">
                    {TYPE_LABELS[column.type]}, already here
                  </Text>
                ) : (
                  <Select
                    id={`import-type-${index}`}
                    label={`Type of ${column.name}`}
                    hideLabel
                    size="small"
                    wrapperClassName="!mb-0 mt-1"
                    value={typeOf(column.name, column.type)}
                    onValueChange={(type) =>
                      setType(column.name, type as FieldType)
                    }
                    options={IMPORT_TYPES.map((type) => ({
                      value: type,
                      label: TYPE_LABELS[type],
                    }))}
                  />
                )}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {preview.rows.map((row, index) => (
            <tr key={index} className="border-t border-separator">
              {preview.columns.map((column) => (
                <td key={column.name} className="px-3 py-1.5 align-top">
                  <Text variant="small" className="line-clamp-2 break-words">
                    {row[column.name] || "–"}
                  </Text>
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
