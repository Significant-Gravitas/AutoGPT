import { useId } from "react";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";
import { isNewResult } from "../../helpers";
import type { HomeTaskCardView } from "../../types";
import type { HomeTaskCardHandlers } from "../../handlerTypes";
import { ExpertByline } from "../ExpertByline/ExpertByline";
import { type AutoFocus, useFocusOnMount } from "../../useFocusOnMount";
import { FileRow } from "@/app/(platform)/copilot/components/ExpertTaskCard/components/FileRow/FileRow";
import { NextStepRow } from "@/app/(platform)/copilot/components/ExpertTaskCard/components/NextStepRow/NextStepRow";
import { ResultPoints } from "@/app/(platform)/copilot/components/ExpertTaskCard/components/ResultPoints/ResultPoints";
import { CardError } from "../CardError/CardError";
import { NewMark } from "./NewMark";
import { WhatIDid } from "./WhatIDid";

interface Props {
  card: HomeTaskCardView;
  handlers: HomeTaskCardHandlers;
  autoFocus?: AutoFocus;
  /** Layout only: how the card fills its place. */
  className?: string;
}

/** A result, as the mock's Ready for you draws it: what was found in a
 *  sentence, up to three points, the file, the steps behind "What I did",
 *  and the one next step as a quiet row at the foot. Marked New until it is
 *  seen. It needs no answer, so it has no "Skip for now". */
export function ResultCard({
  card,
  handlers,
  autoFocus = null,
  className,
}: Props) {
  const headingId = useId();
  useFocusOnMount(headingId, autoFocus);
  const { busyKey, error } = handlers.stateOf(card);
  const result = card.result;

  return (
    <article
      aria-labelledby={headingId}
      aria-busy={busyKey !== null || undefined}
      className={cn(
        "relative z-raised flex flex-col gap-2.5 rounded-3xl bg-surface p-5 smooth-shadow-ring-sm",
        className,
      )}
    >
      <ExpertByline
        expert={card.expert}
        size={40}
        end={isNewResult(card) ? <NewMark /> : null}
      />
      <Text
        id={headingId}
        tabIndex={-1}
        as="h4"
        variant="h5"
        className="mt-1 text-balance break-words"
      >
        {result?.lead || card.ask}
      </Text>
      {result?.countLine ? (
        <Text variant="body-sm" tone="secondary">
          {result.countLine}
        </Text>
      ) : null}
      {result?.points.length ? <ResultPoints points={result.points} /> : null}
      {result?.files.length ? (
        <ul aria-label="Files" className="flex flex-col gap-2">
          {result.files.map((file) => (
            <FileRow
              key={file.id}
              file={file}
              onOpen={() => handlers.openFile(card, file.id)}
            />
          ))}
        </ul>
      ) : null}
      <WhatIDid
        card={card}
        disabled={busyKey !== null}
        onOpenInChat={() => handlers.openInChat(card)}
      />
      {result?.nextStep ? (
        <NextStepRow
          className="mt-auto"
          ask={result.nextStep.ask}
          button={result.nextStep.button}
          busy={busyKey}
          onAccept={() => handlers.answerNextStep(card, true)}
          onDecline={() => handlers.answerNextStep(card, false)}
          footer={<CardError message={error} />}
        />
      ) : null}
    </article>
  );
}
