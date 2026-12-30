import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";
import type { ReactNode } from "react";
import type { HomeTaskCardView } from "../../types";
import type { HomeTaskCardHandlers } from "../../handlerTypes";
import { CardShell } from "../CardShell/CardShell";
import { CardTag } from "../CardTag/CardTag";
import { ExpertByline } from "../ExpertByline/ExpertByline";
import { FactTable } from "../FactTable/FactTable";
import { ForPill } from "../ForPill/ForPill";
import { PreviewPane } from "../PreviewPane/PreviewPane";
import { AskActions } from "./components/AskActions";
import { AskLines } from "./components/AskLines";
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
  /** `compact` is the form inside an Expert's sheet: no work pane, no
   *  shell, and its question an h3 under the sheet's title (h4 on Home). */
  variant?: "hero" | "compact";
  autoFocus?: AutoFocus;
  /** False when another ask on the screen holds its one primary button
   *  (every ask after the first in an Expert's sheet). */
  hasPrimary?: boolean;
}

/** One decision with everything needed to make it: who asks, which task
 *  it is for, the ask, one line on what happens, buttons that say what
 *  will happen, then the parts or steps beside it (under it on a phone). */
export function AskCard({
  card,
  handlers,
  isSkipped = false,
  canSkip = false,
  stepDots,
  variant = "hero",
  autoFocus = null,
  hasPrimary = true,
}: Props) {
  const ask = useAskCard(card, handlers);
  const { headingId, reasonId, ticks, buttons, reason, error, isBusy } = ask;
  const isHero = variant === "hero";
  const namesId = `${headingId}-for`;
  const partsId = `${headingId}-parts`;
  const group =
    card.approvals && card.approvals.parts.length > 1 ? card.approvals : null;
  const parts = group ? partsLine(group, ticks.tickedIds) : "";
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
      {card.title ? (
        <div className={cn("flex", isHero && "mt-4")}>
          <ForPill title={card.title} titleId={namesId} />
        </div>
      ) : null}
      <Text
        id={headingId}
        tabIndex={-1}
        as={isHero ? "h4" : "h3"}
        variant="h4"
        leading="snug"
        className={cn(
          "mb-2 text-balance break-words",
          card.title ? "mt-2.5" : isHero && "mt-4",
        )}
      >
        {card.ask}
      </Text>
      <AskLines
        whyNow={card.whyNow}
        note={card.note}
        progress={card.progress}
      />
      {card.facts?.length ? <FactTable facts={card.facts} /> : null}
      {parts ? (
        // The ticked parts by name, so the approve button says what it acts
        // on: read out only on Home, where the parts pane shows them at any
        // width; shown in an Expert's sheet, which has no parts pane.
        <Text
          id={partsId}
          variant="body-md"
          tone="secondary"
          className={cn("mt-2.5 text-pretty break-words", isHero && "sr-only")}
        >
          {parts}
        </Text>
      ) : null}
      {!isHero && card.choices && card.work?.kind === "preview" ? (
        // What a pick decides on, where there is no work pane: in an
        // Expert's sheet.
        <div className="mt-3.5">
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
        hasPrimary={hasPrimary}
        reason={reason}
        reasonId={reasonId}
        namedBy={card.title ? namesId : undefined}
        partsId={parts ? partsId : undefined}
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
      stackWork
    />
  );
}
