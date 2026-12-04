import { Text } from "@/components/atoms/Text/Text";
import type { ReactNode } from "react";
import type { HomeTaskCardHandlers, HomeTaskCardView } from "../../types";
import { CardShell } from "../CardShell/CardShell";
import { CardTag } from "../CardTag/CardTag";
import { ExpertByline } from "../ExpertByline/ExpertByline";
import { FactTable } from "../FactTable/FactTable";
import { WhyNowPill } from "../WhyNowPill/WhyNowPill";
import { AskActions } from "./components/AskActions";
import { AskWork } from "./components/AskWork";
import { ChoiceList } from "./components/ChoiceList";
import { QuietLinks } from "./components/QuietLinks";
import { hasWorkPane, opensChat } from "./helpers";
import { type AutoFocus, useFocusOnMount } from "../../useFocusOnMount";
import { useAskCard } from "./useAskCard";

interface Props {
  card: HomeTaskCardView;
  handlers: HomeTaskCardHandlers;
  isSkipped?: boolean;
  canSkip?: boolean;
  /** The phone's step dots, at the end of the top row. */
  stepDots?: ReactNode;
  /** `compact` is the form inside an Expert's sheet: no work pane, no shell. */
  variant?: "hero" | "compact";
  autoFocus?: AutoFocus;
}

/** One decision with everything needed to make it. */
export function AskCard({
  card,
  handlers,
  isSkipped = false,
  canSkip = false,
  stepDots,
  variant = "hero",
  autoFocus = null,
}: Props) {
  const { headingId, reasonId, ticks, buttons, reason, error, isBusy } =
    useAskCard(card, handlers);
  const isHero = variant === "hero";
  useFocusOnMount(headingId, autoFocus);

  const main = (
    <>
      {isHero ? (
        <ExpertByline
          expert={card.expert}
          end={
            <>
              {isSkipped ? <CardTag>Skipped</CardTag> : null}
              {stepDots}
            </>
          }
        />
      ) : null}
      <Text
        id={headingId}
        tabIndex={-1}
        as={isHero ? "h2" : "h3"}
        variant="h4"
        leading="snug"
        className={
          isHero
            ? "mt-4 mb-2 text-balance break-words"
            : "mb-2 text-balance break-words"
        }
      >
        {card.ask}
      </Text>
      {card.whyNow ? <WhyNowPill>{card.whyNow}</WhyNowPill> : null}
      {card.facts ? <FactTable facts={card.facts} /> : null}
      {card.note ? (
        <Text variant="body-sm" tone="secondary" className="mt-2.5 text-pretty">
          {card.note}
        </Text>
      ) : null}
      {card.choices ? (
        <ChoiceList
          choices={card.choices}
          disabled={isBusy}
          onChoose={(choice) => handlers.answerQuestion(card, choice)}
        />
      ) : null}
      <AskActions
        buttons={buttons}
        reason={reason}
        reasonId={reasonId}
        error={error}
      />
      <QuietLinks
        disabled={isBusy}
        onOpenInChat={
          opensChat(card) ? undefined : () => handlers.openInChat(card)
        }
        onSkip={isHero && canSkip ? () => handlers.skip(card) : undefined}
      />
    </>
  );

  if (!isHero) {
    return (
      <section
        aria-labelledby={headingId}
        aria-busy={isBusy}
        className="flex flex-col"
      >
        {main}
      </section>
    );
  }

  return (
    <CardShell
      labelledBy={headingId}
      isBusy={isBusy}
      main={main}
      work={hasWorkPane(card) ? <AskWork card={card} ticks={ticks} /> : null}
    />
  );
}
