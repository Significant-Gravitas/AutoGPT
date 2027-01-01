const SKIPPED_FOLDERS = ["__pycache__", "node_modules"];

/**
 * The path a picked file takes among the shared files, or `null` for caches and
 * hidden files. Picking a `_shared` folder stores what is inside it; any other
 * folder keeps its own name, so `references/style.md` stays that.
 */
export function toSharedPath(file: File): string | null {
  const parts = (file.webkitRelativePath || file.name).split("/");
  if (parts.length > 1 && parts[0] === "_shared") parts.shift();
  const isSkipped = parts.some(
    (part) => part.startsWith(".") || SKIPPED_FOLDERS.includes(part),
  );
  return isSkipped ? null : parts.join("/");
}

/** Each part encoded on its own, so the slashes still separate folders. */
export function encodeSharedPath(path: string): string {
  return path.split("/").map(encodeURIComponent).join("/");
}

/** A browser does not report the executable bit, so a `#!` line stands in. */
export async function isScript(file: File): Promise<boolean> {
  return (await file.slice(0, 2).text()) === "#!";
}

export function formatSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${Math.round(bytes / 1024)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function errorMessage(error: unknown): string {
  return error instanceof Error
    ? error.message
    : "An unexpected error occurred.";
}
