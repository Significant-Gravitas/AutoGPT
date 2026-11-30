import type { RunWrite } from "@/app/api/__generated__/models/runWrite";
import type { UndoResult } from "@/app/api/__generated__/models/undoResult";

export function didLine(write: RunWrite) {
  if (write.did === "added") return "Added";
  if (write.did === "deleted") return "Deleted";
  const fields = write.fields ?? [];
  return fields.length ? `Changed ${fields.join(", ")}` : "Changed";
}

export function undoneToast(result: UndoResult) {
  const done = [
    result.deleted ? `deleted ${rowsOf(result.deleted)} it added` : "",
    result.put_back ? `put back ${rowsOf(result.put_back)} it changed` : "",
    result.restored ? `restored ${rowsOf(result.restored)} it deleted` : "",
  ].filter(Boolean);
  const skipped = result.skipped ?? 0;
  return {
    title: done.length ? "Undid the run" : "Nothing to undo",
    description: [
      done.length ? `${capitalised(done.join(", "))}.` : "",
      skipped
        ? `${rowsOf(skipped)} changed since the run, so ${skipped === 1 ? "it stays" : "they stay"} as ${skipped === 1 ? "it is" : "they are"}.`
        : "",
    ]
      .filter(Boolean)
      .join(" "),
  };
}

function rowsOf(count: number) {
  return `${count} ${count === 1 ? "row" : "rows"}`;
}

function capitalised(text: string) {
  return text.charAt(0).toUpperCase() + text.slice(1);
}
