import { useId } from "react";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { plural } from "../../helpers";
import type {
  HomeFinishedTaskView,
  HomeScheduledTaskView,
  HomeTrialReceiptView,
} from "../../types";
import { CardShell } from "../CardShell/CardShell";
import { ExpertByline } from "../ExpertByline/ExpertByline";
import { FactTable } from "../FactTable/FactTable";
import { WhyNowPill } from "../WhyNowPill/WhyNowPill";
import { getEndsLine, getReceiptFacts, getReceiptTitle } from "./helpers";
import { ReceiptSection } from "./ReceiptSection";

interface Props {
  receipt: HomeTrialReceiptView;
  onKeep: () => void;
  onOpenFinished: (task: HomeFinishedTaskView) => void;
  onOpenScheduled: (task: HomeScheduledTaskView) => void;
  /** Handed the button pressed, so focus can go back to it. */
  onSeeAllFinished: (from: HTMLElement) => void;
}

/** A week with work: what it added up to beside the work itself, "Keep my
 *  team", and "Change plan or cancel" in plain sight. */
export function ReceiptWeek({
  receipt,
  onKeep,
  onOpenFinished,
  onOpenScheduled,
  onSeeAllFinished,
}: Props) {
  const headingId = useId();
  const more = receipt.finished - receipt.finishedTasks.length;
  return (
    <CardShell
      labelledBy={headingId}
      main={
        <>
          <ExpertByline expert={receipt.from} />
          <Text
            id={headingId}
            as="h2"
            variant="h4"
            leading="snug"
            className="mt-4 mb-2 text-balance break-words"
          >
            {getReceiptTitle(receipt)}
          </Text>
          <WhyNowPill>{getEndsLine(receipt)}</WhyNowPill>
          <FactTable facts={getReceiptFacts(receipt)} />
          <div className="mt-auto pt-5">
            <Button className="w-full" onClick={onKeep}>
              Keep my team
            </Button>
          </div>
          <div className="mt-1 flex justify-center">
            <Button
              as="NextLink"
              href={receipt.billingHref}
              variant="ghost"
              size="small"
              tone="quiet"
            >
              Change plan or cancel
            </Button>
          </div>
        </>
      }
      work={
        <div className="flex flex-col gap-5">
          <div className="flex flex-col gap-1">
            <ReceiptSection
              title="What the team finished"
              rows={receipt.finishedTasks}
              onOpen={onOpenFinished}
            />
            {more > 0 ? (
              <Button
                variant="ghost"
                size="small"
                tone="quiet"
                className="self-start"
                onClick={(event) => onSeeAllFinished(event.currentTarget)}
              >
                {`See all ${plural(receipt.finished, "finished task", "finished tasks")}`}
              </Button>
            ) : null}
          </div>
          <ReceiptSection
            title="Runs on its own from now on"
            rows={receipt.scheduledTasks}
            onOpen={onOpenScheduled}
          />
        </div>
      }
    />
  );
}
