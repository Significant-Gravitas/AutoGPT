import { useId } from "react";
import { Button } from "@/components/atoms/Button/Button";
import type {
  HomeFinishedTaskView,
  HomeScheduledTaskView,
  HomeTrialReceiptView,
} from "../../types";
import { CardShell } from "../CardShell/CardShell";
import { FactTable } from "../FactTable/FactTable";
import {
  ALWAYS_ON_NOUN,
  FINISHED_NOUN,
  getCardFinished,
  getCardScheduled,
  getReceiptFacts,
  getSeeAllLabel,
} from "./helpers";
import { ReceiptFoot } from "./ReceiptFoot";
import { ReceiptHeader } from "./ReceiptHeader";
import { ReceiptSection } from "./ReceiptSection";

interface Props {
  receipt: HomeTrialReceiptView;
  /** Something waits on the person behind the receipt. */
  hasWaiting: boolean;
  onKeep: () => void;
  onShowWaiting: () => void;
  onOpenFinished: (task: HomeFinishedTaskView) => void;
  onOpenScheduled: (task: HomeScheduledTaskView) => void;
  /** Each is handed the button pressed, so focus can go back to it. */
  onSeeAllFinished: (from: HTMLElement) => void;
  onSeeAllScheduled: (from: HTMLElement) => void;
}

/** A week with work: what it added up to beside the work itself, "Keep my
 *  team", and "Change plan or cancel" in plain sight. */
export function ReceiptWeek({
  receipt,
  hasWaiting,
  onKeep,
  onShowWaiting,
  onOpenFinished,
  onOpenScheduled,
  onSeeAllFinished,
  onSeeAllScheduled,
}: Props) {
  const headingId = useId();
  return (
    <CardShell
      labelledBy={headingId}
      main={
        <>
          <ReceiptHeader receipt={receipt} headingId={headingId} />
          <FactTable facts={getReceiptFacts(receipt)} />
          <div className="mt-auto pt-5">
            <Button className="w-full" onClick={onKeep}>
              Keep my team
            </Button>
          </div>
          <ReceiptFoot
            cancelHref={receipt.billingHref}
            hasWaiting={hasWaiting}
            onShowWaiting={onShowWaiting}
          />
        </>
      }
      work={
        <div className="flex flex-col gap-5">
          <ReceiptSection
            title="What the team finished"
            rows={getCardFinished(receipt)}
            onOpen={onOpenFinished}
            seeAll={getSeeAllLabel(
              receipt.finished,
              receipt.finishedTasks.length,
              FINISHED_NOUN,
              "newest",
            )}
            onSeeAll={onSeeAllFinished}
          />
          <ReceiptSection
            title="Runs on its own from now on"
            rows={getCardScheduled(receipt)}
            onOpen={onOpenScheduled}
            seeAll={getSeeAllLabel(
              receipt.scheduled,
              receipt.scheduledTasks.length,
              ALWAYS_ON_NOUN,
              "first",
            )}
            onSeeAll={onSeeAllScheduled}
          />
        </div>
      }
    />
  );
}
