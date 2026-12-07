import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";
import type { ReactNode } from "react";
import type { HomeTaskCardView } from "../../types";
import type { HomeTaskCardHandlers } from "../../handlerTypes";
import { CardShell } from "../CardShell/CardShell";
import { CardTag } from "../CardTag/CardTag";
import { ExpertByline } from "../ExpertByline/ExpertByline";
import { FactTable } from "../FactTable/FactTable";
import { PreviewPane } from "../PreviewPane/PreviewPane";
import { WhyNowPill } from "../WhyNowPill/WhyNowPill";
import { AskActions } from "./components/AskActions";
import { AskWork } from "./components/AskWork";
import { ChoiceList } from "./components/ChoiceList";
import { QuietLinks } from "./components/QuietLinks";
import { hasWorkPane, opensChat, partsLine } from "./helpers";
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
  const ask = useAskCard(card, handlers);
  const { headingId, reasonId, ticks, buttons, reason, error, isBusy } = ask;
  const isHero = variant === "hero";
  const namesId = `${headingId}-for`;
  const named = card.facts?.some((fact) => fact.names) ? namesId : undefined;
  const partsId = `${headingId}-parts`;
  const group =
    card.approvals && card.approvals.parts.length > 1 ? card.approvals : null;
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
      {card.facts ? <FactTable facts={card.facts} namesId={namesId} /> : null}
      {group ? (
        // The parts by name, where the list with its ticks is not: on a
        // narrow Home and in an Expert's sheet. On a wide Home only screen
        // readers get it, so the buttons it describes say what they act on.
        <Text
          id={partsId}
          variant="body-md"
          tone="secondary"
          className={cn(
            "mt-2.5 text-pretty break-words",
            isHero && "@min-[580px]:sr-only",
          )}
        >
          {partsLine(group)}
        </Text>
      ) : null}
      {card.note ? (
        <Text variant="body-sm" tone="secondary" className="mt-2.5 text-pretty">
          {card.note}
        </Text>
      ) : null}
      {card.choices && card.work?.kind === "preview" ? (
        // What a pick decides on, where the work pane is not: on a narrow
        // Home and in an Expert's sheet.
        <div className={cn("mt-3.5", isHero && "@min-[580px]:hidden")}>
          <PreviewPane sections={card.work.sections} note={card.work.note} />
        </div>
      ) : null}
      {card.choices ? (
        <ChoiceList
          choices={card.choices}
          disabled={isBusy}
          idOf={ask.choiceIdOf}
          busyId={ask.busyChoiceId}
          onChoose={ask.choose}
        />
      ) : null}
      <AskActions
        buttons={buttons}
        reason={reason}
        reasonId={reasonId}
        namedBy={
          [named, group ? partsId : undefined].filter(Boolean).join(" ") ||
          undefined
        }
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
