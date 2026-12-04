import { type ReactNode, useId } from "react";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import type { HomeTaskCardHandlers, HomeTaskCardView } from "../../types";
import { AskWork } from "../AskCard/components/AskWork";
import { QuietLinks } from "../AskCard/components/QuietLinks";
import { hasWorkPane } from "../AskCard/helpers";
import { CardShell } from "../CardShell/CardShell";
import { CardTag } from "../CardTag/CardTag";
import { ExpertByline } from "../ExpertByline/ExpertByline";
import { useApprovalTicks } from "../GroupedApprovals/useApprovalTicks";
import { useFocusOnMount } from "../../useFocusOnMount";
import { FileRow } from "./FileRow";

interface Props {
  card: HomeTaskCardView;
  handlers: HomeTaskCardHandlers;
  isSkipped?: boolean;
  canSkip?: boolean;
  stepDots?: ReactNode;
  autoFocus?: boolean;
}

/** A new result: what came back, its files, and the one next step. */
export function ResultCard({
  card,
  handlers,
  isSkipped = false,
  canSkip = false,
  stepDots,
  autoFocus = false,
}: Props) {
  const headingId = useId();
  useFocusOnMount(headingId, autoFocus);
  const ticks = useApprovalTicks(null);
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
      {result ? (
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
        <div className="mt-auto pt-4">
          <div className="flex flex-col gap-3 border-t border-separator pt-4">
            <Text variant="body-md" weight="medium" tone="primary">
              {result.nextStep.ask}
            </Text>
            <div className="flex flex-wrap gap-2">
              <Button
                className="min-w-0 flex-1 basis-32"
                onClick={() => handlers.answerNextStep(card, true)}
              >
                {result.nextStep.button}
              </Button>
              <Button
                variant="secondary"
                className="min-w-0 flex-1 basis-32"
                onClick={() => handlers.answerNextStep(card, false)}
              >
                Not now
              </Button>
            </div>
          </div>
        </div>
      ) : null}
      <QuietLinks
        onOpenInChat={() => handlers.openInChat(card)}
        onSkip={canSkip ? () => handlers.skip(card) : undefined}
      />
    </>
  );

  return (
    <CardShell
      labelledBy={headingId}
      main={main}
      work={hasWorkPane(card) ? <AskWork card={card} ticks={ticks} /> : null}
    />
  );
}
