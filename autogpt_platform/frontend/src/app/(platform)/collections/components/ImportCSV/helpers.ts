import type { ImportColumn } from "@/app/api/__generated__/models/importColumn";
import type { ImportPreview } from "@/app/api/__generated__/models/importPreview";
import type { ImportResult } from "@/app/api/__generated__/models/importResult";
import { FieldType } from "@/app/api/__generated__/models/fieldType";

export const IMPORT_TYPES: FieldType[] = [
  FieldType.text,
  FieldType.number,
  FieldType.date,
  FieldType.select,
  FieldType.checkbox,
  FieldType.texturl,
  FieldType.textemail,
  FieldType.textphone,
];

export const NO_KEY = "__none__";

export function nameFromFile(fileName: string) {
  return fileName.replace(/\.(csv|tsv|txt)$/i, "").slice(0, 80) || "Imported";
}

/** The columns whose type the person changed from the guess, which is all
 *  the import needs to be told. */
export function changedTypes(
  columns: ImportColumn[],
  chosen: Record<string, FieldType>,
) {
  return columns.flatMap((c) => {
    const type = pickedType(chosen, c.name);
    return !c.field && type && type !== c.type ? [{ name: c.name, type }] : [];
  });
}

/** The candidates whose type, as picked or guessed, can be a key. */
export function keyOptions(
  preview: ImportPreview,
  chosen: Record<string, FieldType>,
) {
  return (preview.key_candidates ?? []).filter((name) => {
    const guessed = preview.columns.find((c) => c.name === name)?.type;
    const type = pickedType(chosen, name) ?? guessed;
    return type !== undefined && preview.key_types.includes(type);
  });
}

/** The type the person picked for a column; a column named like an object's
 *  built-in key ("constructor") has none until they pick. */
export function pickedType(chosen: Record<string, FieldType>, column: string) {
  return Object.hasOwn(chosen, column) ? chosen[column] : undefined;
}

export function importToast(result: ImportResult, into: string) {
  const parts = [
    counted(result.added ?? 0, "row added", "rows added"),
    counted(result.updated ?? 0, "row updated", "rows updated"),
  ].filter(Boolean);
  const held = result.held ?? 0;
  if (held) {
    parts.push(
      `${counted(held, "imported value waits", "imported values wait")} for your review; your own ${held === 1 ? "edit stays" : "edits stay"} until then`,
    );
  }
  const skipped = result.skipped ?? 0;
  if (skipped) {
    const first = result.skipped_rows?.[0];
    parts.push(
      `${counted(skipped, "row", "rows")} skipped` +
        (first ? ` (line ${first.line}: ${first.reason})` : ""),
    );
  }
  const summary = parts.length ? `${parts.join(", ")}.` : "Nothing changed.";
  if (result.stopped) {
    return {
      title: `The import into ${into} stopped part way`,
      description: `${result.stopped}. ${summary}`,
      variant: "destructive" as const,
    };
  }
  return { title: `Imported into ${into}`, description: summary };
}

function counted(n: number, one: string, many: string) {
  if (!n) return "";
  return `${n.toLocaleString("en-US")} ${n === 1 ? one : many}`;
}
