import { useShareIntentContext } from "expo-share-intent";

import { IncomingShareSheet } from "./components/IncomingShareSheet/IncomingShareSheet";
import { shareKey, sharedContent } from "./helpers";
import { shareCopyFolders } from "./sharedCopies";

/** Opens the share sheet over the app when another app has shared something. */
export function ShareIntake() {
  const { hasShareIntent, shareIntent, resetShareIntent } = useShareIntentContext();
  if (!hasShareIntent) return null;
  const content = sharedContent(shareIntent, shareCopyFolders());
  return (
    <IncomingShareSheet
      key={shareKey(content)}
      content={content}
      onDone={() => resetShareIntent()}
    />
  );
}
