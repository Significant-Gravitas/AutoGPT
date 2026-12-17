import { useState } from "react";
import { Key, storage } from "@/services/storage/local-storage";
import { getKeptConfirmation } from "./components/TrialReceipt/helpers";
import type { HomeTrialReceiptView } from "./types";
import { useConfirmation } from "./useConfirmation";
import type { AutoFocus } from "./useFocusOnMount";

/** In a trial's last day the receipt leads Home until the person keeps
 *  their team, which is remembered for that trial on this browser. Asking
 *  for what waits behind it sets it aside for this visit only: nothing
 *  was decided about the plan. Either way Home carries on as usual and
 *  focus goes to its heading. */
export function useTrialReceipt(
  receipt: HomeTrialReceiptView | null | undefined,
) {
  const [keptKey, setKeptKey] = useState(() =>
    storage.get(Key.HOME_TRIAL_RECEIPT_KEPT),
  );
  const [asideKey, setAsideKey] = useState<string | null>(null);
  const [focus, setFocus] = useState<AutoFocus>(null);
  const { confirmation, show } = useConfirmation();
  const shown =
    receipt && receipt.key !== keptKey && receipt.key !== asideKey
      ? receipt
      : null;

  /** With a card still waiting, the confirmation doesn't say there is
   *  nothing else to do. */
  function keep({ hasWaiting }: { hasWaiting: boolean }) {
    if (!shown) return;
    storage.set(Key.HOME_TRIAL_RECEIPT_KEPT, shown.key);
    setKeptKey(shown.key);
    show(getKeptConfirmation(shown, hasWaiting));
    setFocus("always");
  }

  function showWaiting() {
    if (!shown) return;
    setAsideKey(shown.key);
    setFocus("always");
  }

  return { receipt: shown, confirmation, focus, keep, showWaiting };
}
