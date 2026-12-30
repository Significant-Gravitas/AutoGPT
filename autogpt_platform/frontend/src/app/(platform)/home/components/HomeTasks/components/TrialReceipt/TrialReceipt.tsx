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
  /** A task is being worked on now, or waits on the person. */
  isUnderWay: boolean;
  startingId: string | null;
  canStart: boolean;
  onKeep: () => void;
  onShowWaiting: () => void;
  onStart: (starter: HomeTaskStarterView) => void;
  onMessageOtto: () => void;
  onOpenFinished: (task: HomeFinishedTaskView) => void;
  onOpenScheduled: (task: HomeScheduledTaskView) => void;
  onSeeAllFinished: (from: HTMLElement) => void;
  onSeeAllScheduled: (from: HTMLElement) => void;
}

/** Otto's card in a trial's last day: the week as a receipt before the
 *  card is charged, or, when nothing was done, one task to start now. */
export function TrialReceipt({
  receipt,
  startingId,
  canStart,
  isUnderWay,
  onStart,
  onMessageOtto,
  ...shared
}: Props) {
  if (isEmptyWeek(receipt)) {
    const starterId = receipt.starter?.id ?? null;
    return (
      <ReceiptEmptyWeek
        receipt={receipt}
        hasWaiting={shared.hasWaiting}
        isUnderWay={isUnderWay}
        isStarting={starterId !== null && startingId === starterId}
        canStart={canStart && !startingId}
        onStart={onStart}
        onKeep={shared.onKeep}
        onMessageOtto={onMessageOtto}
        onShowWaiting={shared.onShowWaiting}
      />
    );
  }
  return <ReceiptWeek receipt={receipt} {...shared} />;
}
