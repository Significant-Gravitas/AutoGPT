import { useId } from "react";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import type { HomeTaskStarterView, HomeTrialReceiptView } from "../../types";
import { CardShell } from "../CardShell/CardShell";
import { ExpertByline } from "../ExpertByline/ExpertByline";
import { SheetRow } from "../SheetParts/SheetRow";
import { WhyNowPill } from "../WhyNowPill/WhyNowPill";
import { EMPTY_WEEK_LINE, getEndsLine, getReceiptTitle } from "./helpers";

interface Props {
  receipt: HomeTrialReceiptView;
  /** Something waits on the person behind the receipt. */
  hasWaiting: boolean;
  isStarting: boolean;
  canStart: boolean;
  onStart: (starter: HomeTaskStarterView) => void;
  onMessageOtto: () => void;
  onShowWaiting: () => void;
}

/** A week with nothing done: one line, one task to start now, and the way
 *  to cancel. */
export function ReceiptEmptyWeek({
  receipt,
  hasWaiting,
  isStarting,
  canStart,
  onStart,
  onMessageOtto,
  onShowWaiting,
}: Props) {
  const headingId = useId();
  const starter = receipt.starter;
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
          <Text variant="body-md" tone="body" className="mt-3.5 text-pretty">
            {EMPTY_WEEK_LINE}
          </Text>
          {/* Below 580 px the work pane is hidden: the task to start is
              named here instead, so the button never asks blind. */}
          {starter ? (
            <div className="mt-3.5 rounded-2xl bg-surface-muted px-2.5 py-0.5 @min-[580px]:hidden">
              <StarterRow starter={starter} />
            </div>
          ) : null}
          <div className="mt-auto flex flex-wrap gap-2 pt-5">
            {starter ? (
              <Button
                className="min-w-0 flex-1 basis-40"
                loading={isStarting}
                disabled={!canStart}
                onClick={() => onStart(starter)}
              >
                {`Give ${starter.expert.name} this task`}
              </Button>
            ) : (
              <Button
                className="min-w-0 flex-1 basis-40"
                onClick={onMessageOtto}
              >
                {`Tell ${receipt.from.name} what to work on`}
              </Button>
            )}
            <Button
              as="NextLink"
              href={receipt.billingHref}
              variant="secondary"
              className="min-w-0 flex-1 basis-40"
            >
              Change plan or cancel
            </Button>
          </div>
          {hasWaiting ? (
            <div className="mt-1 flex justify-center">
              <Button
                variant="ghost"
                size="small"
                tone="quiet"
                onClick={onShowWaiting}
              >
                Show what needs you
              </Button>
            </div>
          ) : null}
        </>
      }
      work={
        starter ? (
          <div className="flex flex-col gap-1">
            <Text as="h3" variant="body-sm" weight="medium" tone="secondary">
              An idea from what you told me
            </Text>
            <StarterRow starter={starter} />
          </div>
        ) : null
      }
    />
  );
}

function StarterRow({ starter }: { starter: HomeTaskStarterView }) {
  return (
    <SheetRow
      expert={starter.expert}
      title={starter.title}
      line={starter.why || starter.ask}
      dense
    />
  );
}
