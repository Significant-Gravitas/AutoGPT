import { useState } from "react";
import { Keyboard } from "react-native";

import { hasAskedForPush, isPushOff } from "./pushState";
import { pushStatus } from "./registerForPush";

/** Offers push once, after the first message of a chat has gone out. */
export function usePushPrimer() {
  const [isVisible, setIsVisible] = useState(false);

  async function offer() {
    if (hasAskedForPush() || isPushOff()) return;
    if ((await pushStatus()) !== "off") return;
    // The keyboard would sit over the sheet.
    Keyboard.dismiss();
    setIsVisible(true);
  }

  function close() {
    setIsVisible(false);
  }

  return { isVisible, offer, close };
}
