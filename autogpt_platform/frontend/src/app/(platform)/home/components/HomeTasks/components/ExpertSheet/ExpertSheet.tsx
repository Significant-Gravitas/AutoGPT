import { BubbleChatIcon } from "@hugeicons/core-free-icons";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import {
  Sheet,
  SheetContent,
  SheetDescription,
  SheetTitle,
} from "@/components/molecules/Sheet/Sheet";
import type {
  HomeScheduledTaskView,
  HomeTaskCardView,
  HomeTeamMemberView,
} from "../../types";
import type { HomeTaskCardHandlers } from "../../handlerTypes";
import { useSheetSide } from "../../useSheetSide";
import { AskCard } from "../AskCard/AskCard";
import { ExpertFace } from "../ExpertByline/ExpertByline";
import { SheetRow, SheetSection } from "../SheetParts/SheetRow";

interface Props {
  member: HomeTeamMemberView | null;
  cards: HomeTaskCardView[];
  scheduled: HomeScheduledTaskView[];
  handlers: HomeTaskCardHandlers;
  onClose: () => void;
  onMessage: () => void;
  /** Where focus goes once the sheet has closed. */
  onCloseAutoFocus: (event: Event) => void;
}

/** One teammate's tasks: what needs you, new results, what is scheduled. */
export function ExpertSheet({
  member,
  cards,
  scheduled,
  handlers,
  onClose,
  onMessage,
  onCloseAutoFocus,
}: Props) {
  const expert = member?.expert;
  const asks = cards.filter((card) => card.kind !== "result");
  const results = cards.filter((card) => card.kind === "result");
  const working = workingLine(member);
  const isFree =
    !asks.length && !results.length && !scheduled.length && !working;
  const sheet = useSheetSide();

  return (
    <Sheet open={Boolean(member)} onOpenChange={(open) => !open && onClose()}>
      <SheetContent
        side={sheet.side}
        onCloseAutoFocus={onCloseAutoFocus}
        className={
          sheet.isPhone
            ? "flex max-h-[85dvh] w-full flex-col"
            : "flex w-full flex-col sm:max-w-[28.75rem]"
        }
      >
        {expert ? (
          <>
            <div className="flex items-center gap-3 pr-8">
              <ExpertFace expert={expert} size={44} />
              <div className="min-w-0">
                <SheetTitle>{expert.name}</SheetTitle>
                <SheetDescription>{expert.role}</SheetDescription>
              </div>
            </div>
            <div className="-mx-1 flex min-h-0 flex-1 flex-col gap-6 overflow-y-auto px-1">
              {asks.map((card) => (
                <div
                  key={card.id}
                  className="border-b border-separator pb-5 last:border-b-0"
                >
                  <AskCard card={card} handlers={handlers} variant="compact" />
                </div>
              ))}
              {results.length ? (
                <SheetSection title="New">
                  {results.map((card) => (
                    <SheetRow
                      key={card.id}
                      expert={card.expert}
                      title={card.ask}
                      line={card.result?.summary ?? ""}
                      onOpen={() => handlers.openInChat(card)}
                    />
                  ))}
                </SheetSection>
              ) : null}
              {working ? (
                <SheetSection title="Working now">
                  <SheetRow expert={expert} title={working} line={WORKING} />
                </SheetSection>
              ) : null}
              {scheduled.length ? (
                <SheetSection title="Always on">
                  {scheduled.map((task) => (
                    <SheetRow
                      key={task.id}
                      expert={task.expert}
                      title={task.title}
                      line={task.line}
                      end={task.when}
                    />
                  ))}
                </SheetSection>
              ) : null}
              {isFree ? (
                <Text variant="body-md" tone="secondary">
                  {`${expert.name} is free. Hand over a task below.`}
                </Text>
              ) : null}
            </div>
            <div className="border-t border-separator pt-4">
              <Button
                className="w-full"
                leadingIcon={BubbleChatIcon}
                onClick={onMessage}
              >
                {`Message ${expert.name}`}
              </Button>
            </div>
          </>
        ) : null}
      </SheetContent>
    </Sheet>
  );
}

const WORKING = "Working on it now";

/** What a working teammate is doing: their line, else how much they have. */
function workingLine(member: HomeTeamMemberView | null) {
  const count = member?.counts?.working ?? 0;
  if (member?.state !== "working" && count === 0) return null;
  if (member?.line) return member.line;
  return count > 1 ? `Working on ${count} tasks` : "Working on a task";
}
