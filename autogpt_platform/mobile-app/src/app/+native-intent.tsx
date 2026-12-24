import { takeDictationMarker } from "@/features/promptLink/dictationMarker";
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
    const parsed = parsePromptLink(path);
    if (!parsed) return path;
    // Any app can ask for dictation; only our own action may start the
    // microphone. Without its marker the text still lands, unheard.
    const { dictate, dictationToken, ...link } = parsed;
    const dictationExpiresAt = dictate && dictationToken
      ? takeDictationMarker(dictationToken)
      : undefined;
    holdPrompt({ ...link, dictationExpiresAt });
    // Home checks the expert against a list fetched after the link came in.
    const teamQuery = { queryKey: expertKeys.list, exact: true };
    void queryClient.cancelQueries(teamQuery).then(() => queryClient.invalidateQueries(teamQuery));
    return "/";
  } catch {
    return path;
  }
}
