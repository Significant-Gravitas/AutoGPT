import { isShareLink } from "@/features/shareIn/helpers";

/**
 * The iOS share extension opens the app with a link that names no page; the
 * share sheet reads what it carries. A cold start goes Home, and an open app
 * stays where it is, with the sheet over it.
 */
export function redirectSystemPath({ path, initial }: { path: string; initial: boolean }) {
  if (isShareLink(path)) return initial ? "/" : null;
  return path;
}
