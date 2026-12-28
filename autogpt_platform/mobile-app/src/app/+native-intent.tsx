import { takeWidgetDictation } from "@/features/homeWidget/homeWidget";
import { takeDictationMarker } from "@/features/promptLink/dictationMarker";
import { holdPrompt } from "@/features/promptLink/heldPrompt";
import { parsePromptLink } from "@/features/promptLink/helpers";
import { isShareLink } from "@/features/shareIn/helpers";
import { expertKeys } from "@/lib/api/experts";
import { queryClient } from "@/lib/session";

/**
 * Every link that opens the app passes here first.
 *
 * The iOS share extension opens the app with a link that names no page; the
 * share sheet reads what it carries. A cold start goes Home, and an open app
 * stays where it is, with the sheet over it.
 *
 * A prompt link is held for Home and the app goes to Home: a route of its own
 * would be dropped while the signed-in screens are not there yet (signed out,
 * or still starting).
 */
export function redirectSystemPath({ path, initial }: { path: string; initial: boolean }) {
  if (isShareLink(path)) return initial ? "/" : null;
  try {
    const parsed = parsePromptLink(path);
    if (!parsed) return path;
    // Any app can ask for dictation; only our own Shortcuts action or our
    // home-screen widget may start the microphone. Without the action's marker
    // or the widget's pass the text still lands, unheard.
    const { dictate, dictationToken, ...link } = parsed;
    const dictationExpiresAt = dictate && dictationToken
      ? (takeDictationMarker(dictationToken) ?? takeWidgetDictation(dictationToken))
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
