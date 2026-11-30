import type { PutBackResult } from "@/app/api/__generated__/models/putBackResult";
import type { RestoreResult } from "@/app/api/__generated__/models/restoreResult";

export function putBackToast(result: PutBackResult) {
  const skipped = result.skipped ?? [];
  return {
    title: `Put back ${listOf(result.put_back)}`,
    description: skipped.length
      ? `${listOf(skipped)} changed since, so ${skipped.length === 1 ? "it stays" : "they stay"} as ${skipped.length === 1 ? "it is" : "they are"}.`
      : undefined,
  };
}

export function restoreToast(result: RestoreResult) {
  const others = result.restored - 1;
  const parts = [
    others > 0
      ? `${others} ${others === 1 ? "row" : "rows"} that went with it`
      : "",
    result.relinked
      ? `${result.relinked} ${result.relinked === 1 ? "link" : "links"} to it`
      : "",
  ].filter(Boolean);
  return {
    title: `Restored ${result.title}`,
    description: parts.length ? `With ${parts.join(" and ")}.` : undefined,
  };
}

export function listOf(names: string[]) {
  if (names.length <= 1) return names.join("");
  return `${names.slice(0, -1).join(", ")} and ${names[names.length - 1]}`;
}
