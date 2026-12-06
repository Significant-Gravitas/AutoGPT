import { useId } from "react";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import type { HomeTaskStarterView, HomeTrialReceiptView } from "../../types";
import { CardShell } from "../CardShell/CardShell";
import { SheetRow } from "../SheetParts/SheetRow";
import {
  EMPTY_WEEK_LINE,
  giveTaskButton,
  tellWhatToWorkOnButton,
  UNDER_WAY_LINE,
} from "./helpers";
import { ReceiptFoot } from "./ReceiptFoot";
import { ReceiptHeader } from "./ReceiptHeader";

interface Props {
  receipt: HomeTrialReceiptView;
  /** Something waits on the person behind the receipt. */
  hasWaiting: boolean;
  /** A task is being worked on now, or waits on the person: no second one
   *  is offered. */
  isUnderWay: boolean;
  isStarting: boolean;
  canStart: boolean;
  onStart: (starter: HomeTaskStarterView) => void;
  onKeep: () => void;
  onMessageOtto: () => void;
  onShowWaiting: () => void;
}

/** A trial with nothing done: one line, one task to start now (or, with
 *  one under way or waiting on the person, a way to let Home carry on),
 *  and the way to cancel. */
export function ReceiptEmptyWeek({
  receipt,
  hasWaiting,
  isUnderWay,
  isStarting,
  canStart,
  onStart,
  onKeep,
  onMessageOtto,
  onShowWaiting,
}: Props) {
  const headingId = useId();
  const starter = isUnderWay ? null : receipt.starter;
  const give = starter ? giveTaskButton(starter.expert.name) : null;
  const tell = tellWhatToWorkOnButton(receipt.from.name);
  return (
    <CardShell
      labelledBy={headingId}
      main={
        <>
          <ReceiptHeader receipt={receipt} headingId={headingId} />
          <Text variant="body-md" tone="body" className="mt-3.5 text-pretty">
            {isUnderWay ? UNDER_WAY_LINE : EMPTY_WEEK_LINE}
          </Text>
          {/* Below 580 px the work pane is hidden: the task to start is
              named here instead, so the button never asks blind. */}
          {starter ? (
            <div className="mt-3.5 rounded-2xl bg-surface-muted px-1.5 py-0.5 @min-[580px]:hidden">
              <StarterRow starter={starter} />
            </div>
          ) : null}
          <div className="mt-auto flex flex-wrap gap-2 pt-5">
            {isUnderWay ? (
              <Button className="flex-auto" onClick={onKeep}>
                Keep my team
              </Button>
            ) : starter && give ? (
              <Button
                className="flex-auto"
                loading={isStarting}
                disabled={!canStart}
                aria-label={give.ariaLabel}
                onClick={() => onStart(starter)}
              >
                {give.label}
              </Button>
            ) : (
              <Button
                className="flex-auto"
                aria-label={tell.ariaLabel}
                onClick={onMessageOtto}
              >
                {tell.label}
              </Button>
            )}
            <Button
              as="NextLink"
              href={receipt.billingHref}
              variant="secondary"
              className="flex-auto"
            >
              Change plan or cancel
            </Button>
          </div>
          <ReceiptFoot hasWaiting={hasWaiting} onShowWaiting={onShowWaiting} />
        </>
      }
      work={
        starter ? (
          <div className="flex flex-col gap-1">
            <Text as="h3" variant="body-sm" weight="medium" tone="secondary">
              An idea from what you told me
            </Text>
            <div className="-mx-2">
              <StarterRow starter={starter} />
            </div>
          </div>
        ) : null
      }
    />
  );
}

interface StarterRowProps {
  starter: HomeTaskStarterView;
}

function StarterRow({ starter }: StarterRowProps) {
  return (
    <SheetRow
      expert={starter.expert}
      title={starter.title}
      line={starter.why || starter.ask}
      dense
    />
  );
}
