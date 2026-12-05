import { type ReactNode, useId } from "react";
import { Text } from "@/components/atoms/Text/Text";
import type { HomeTaskCardView } from "../../types";
import type { HomeTaskCardHandlers } from "../../handlerTypes";
import { AskWork } from "../AskCard/components/AskWork";
import { QuietLinks } from "../AskCard/components/QuietLinks";
import { hasWorkPane } from "../AskCard/helpers";
import { CardShell } from "../CardShell/CardShell";
import { CardTag } from "../CardTag/CardTag";
import { ExpertByline } from "../ExpertByline/ExpertByline";
import { useApprovalTicks } from "../GroupedApprovals/useApprovalTicks";
import { type AutoFocus, useFocusOnMount } from "../../useFocusOnMount";
import { FileRow } from "./FileRow";
import { NextStepOffer } from "./NextStepOffer";

interface Props {
  card: HomeTaskCardView;
  handlers: HomeTaskCardHandlers;
  isSkipped?: boolean;
  stepDots?: ReactNode;
  autoFocus?: AutoFocus;
}

/** A new result: what came back, its files, and the one next step. It
 *  needs no answer, so it has no "Skip for now": the stepper moves on. */
export function ResultCard({
  card,
  handlers,
  isSkipped = false,
  stepDots,
  autoFocus = null,
}: Props) {
  const headingId = useId();
  useFocusOnMount(headingId, autoFocus);
  const ticks = useApprovalTicks(null, {
    unticked: [],
    onChange: (ids) => handlers.setUnticked(card, ids),
  });
  const { busyKey, error } = handlers.stateOf(card);
  const result = card.result;

  const main = (
    <>
      <ExpertByline
        expert={card.expert}
        end={
          <>
            {isSkipped ? <CardTag>Skipped</CardTag> : <CardTag>New</CardTag>}
            {stepDots}
          </>
        }
      />
      <Text
        id={headingId}
        tabIndex={-1}
        as="h2"
        variant="h4"
        leading="snug"
        className="mt-4 mb-2 text-balance break-words"
      >
        {card.ask}
      </Text>
      {result?.summary ? (
        <Text variant="body-md" tone="body" className="text-pretty">
          {result.summary}
        </Text>
      ) : null}
      {result && result.files.length > 0 ? (
        <ul aria-label="Files" className="mt-3 flex flex-col gap-2">
          {result.files.map((file) => (
            <FileRow
              key={file.id}
              file={file}
              onOpen={() => handlers.openFile(card, file.id)}
            />
          ))}
        </ul>
      ) : null}
      {result?.nextStep ? (
        <NextStepOffer
          ask={result.nextStep.ask}
          button={result.nextStep.button}
          busyKey={busyKey}
          error={error}
          onAnswer={(accept) => handlers.answerNextStep(card, accept)}
        />
      ) : null}
      <QuietLinks
        disabled={busyKey !== null}
        onOpenInChat={() => handlers.openInChat(card)}
      />
    </>
  );

  return (
    <CardShell
      labelledBy={headingId}
      isBusy={busyKey !== null}
      main={main}
      work={hasWorkPane(card) ? <AskWork card={card} ticks={ticks} /> : null}
    />
  );
}
