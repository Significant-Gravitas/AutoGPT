import { useState } from "react";
import { Key, storage } from "@/services/storage/local-storage";
import { getKeptConfirmation } from "./components/TrialReceipt/helpers";
import type { HomeTrialReceiptView } from "./types";
import { useConfirmation } from "./useConfirmation";
import type { AutoFocus } from "./useFocusOnMount";

/** In a trial's last day the receipt leads Home until the person keeps
 *  their team, or asks for what waits behind it. Either answer is kept for
 *  that trial on this browser; then Home carries on as usual and focus goes
 *  to its heading. */
export function useTrialReceipt(
  receipt: HomeTrialReceiptView | null | undefined,
) {
  const [keptKey, setKeptKey] = useState(() =>
    storage.get(Key.HOME_TRIAL_RECEIPT_KEPT),
  );
  const [focus, setFocus] = useState<AutoFocus>(null);
  const { confirmation, show } = useConfirmation();
  const shown = receipt && receipt.key !== keptKey ? receipt : null;

  function close(confirm: boolean) {
    if (!shown) return;
    storage.set(Key.HOME_TRIAL_RECEIPT_KEPT, shown.key);
    setKeptKey(shown.key);
    if (confirm) show(getKeptConfirmation(shown));
    setFocus("always");
  }

  return {
    receipt: shown,
    confirmation,
    focus,
    keep: () => close(true),
    showWaiting: () => close(false),
  };
}
