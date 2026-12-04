import type {
  HomeFinishedTaskView,
  HomeScheduledTaskView,
  HomeTaskStarterView,
  HomeTrialReceiptView,
} from "../../types";
import { isEmptyWeek } from "./helpers";
import { ReceiptEmptyWeek } from "./ReceiptEmptyWeek";
import { ReceiptWeek } from "./ReceiptWeek";

interface Props {
  receipt: HomeTrialReceiptView;
  /** Something waits on the person behind the receipt. */
  hasWaiting: boolean;
  startingId: string | null;
  canStart: boolean;
  onKeep: () => void;
  onShowWaiting: () => void;
  onStart: (starter: HomeTaskStarterView) => void;
  onMessageOtto: () => void;
  onOpenFinished: (task: HomeFinishedTaskView) => void;
  onOpenScheduled: (task: HomeScheduledTaskView) => void;
  onSeeAllFinished: (from: HTMLElement) => void;
}

/** Otto's card in a trial's last day: the week as a receipt before the
 *  card is charged, or, when nothing was done, one task to start now. */
export function TrialReceipt({
  receipt,
  hasWaiting,
  startingId,
  canStart,
  onKeep,
  onShowWaiting,
  onStart,
  onMessageOtto,
  onOpenFinished,
  onOpenScheduled,
  onSeeAllFinished,
}: Props) {
  if (isEmptyWeek(receipt)) {
    const starterId = receipt.starter?.id ?? null;
    return (
      <ReceiptEmptyWeek
        receipt={receipt}
        hasWaiting={hasWaiting}
        isStarting={starterId !== null && startingId === starterId}
        canStart={canStart && !startingId}
        onStart={onStart}
        onMessageOtto={onMessageOtto}
        onShowWaiting={onShowWaiting}
      />
    );
  }
  return (
    <ReceiptWeek
      receipt={receipt}
      onKeep={onKeep}
      onOpenFinished={onOpenFinished}
      onOpenScheduled={onOpenScheduled}
      onSeeAllFinished={onSeeAllFinished}
    />
  );
}
