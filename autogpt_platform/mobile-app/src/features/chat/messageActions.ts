import * as Clipboard from "expo-clipboard";
import { Share } from "react-native";

import { chooseAction } from "@/lib/actionMenu";
import { tapMenu } from "@/lib/haptics";

/**
 * The long-press menu on a message: copy or share its words, or open them to
 * select a part to quote in the composer.
 */
export async function openMessageActions(
  text: string,
  onSelectText?: (text: string) => void,
) {
  if (!text) return;
  tapMenu();
  const action = await chooseAction(
    "Message",
    [
      { id: "copy", label: "Copy" },
      ...(onSelectText ? [{ id: "select" as const, label: "Select Text" }] : []),
      { id: "share", label: "Share" },
    ],
    { hideTitleOnIOS: true },
  );
  if (action === "copy") await Clipboard.setStringAsync(text);
  if (action === "select") onSelectText?.(text);
  if (action === "share") await Share.share({ message: text }).catch(() => undefined);
}
