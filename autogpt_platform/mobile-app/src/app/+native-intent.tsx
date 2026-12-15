import { holdPrompt } from "@/features/promptLink/heldPrompt";
import { parsePromptLink } from "@/features/promptLink/helpers";
import { expertKeys } from "@/lib/api/experts";
import { queryClient } from "@/lib/session";

/**
 * Every link that opens the app passes here first. A prompt link is held for
 * Home and the app goes to Home: a route of its own would be dropped while
 * the signed-in screens are not there yet (signed out, or still starting).
 */
export function redirectSystemPath({ path }: { path: string; initial: boolean }) {
  try {
    const link = parsePromptLink(path);
    if (!link) return path;
    holdPrompt(link);
    // Home checks the expert against a list fetched after the link came in.
    void queryClient.invalidateQueries({ queryKey: expertKeys.list });
    return "/";
  } catch {
    return path;
  }
}
