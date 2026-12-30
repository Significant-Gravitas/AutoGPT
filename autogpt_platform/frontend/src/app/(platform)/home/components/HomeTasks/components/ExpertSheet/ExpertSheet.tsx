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
  HomeFinishedTaskView,
  HomeScheduledTaskView,
  HomeTaskCardView,
  HomeTeamMemberView,
  HomeWorkingTaskView,
} from "../../types";
import type { HomeTaskCardHandlers } from "../../handlerTypes";
import { isNewResult } from "../../helpers";
import { useSheetSide } from "../../useSheetSide";
import { AskCard } from "../AskCard/AskCard";
import { ExpertFace } from "../ExpertByline/ExpertByline";
import { SheetRow, SheetSection } from "../SheetParts/SheetRow";

interface Props {
  member: HomeTeamMemberView | null;
  cards: HomeTaskCardView[];
  scheduled: HomeScheduledTaskView[];
  /** What they finished this week. */
  finished?: HomeFinishedTaskView[];
  handlers: HomeTaskCardHandlers;
  /** Each listed task opens its chat; a row with nothing to open (a
   *  working line whose task is not known) stays plain. */
  onOpenWorking?: (task: HomeWorkingTaskView) => void;
  onOpenScheduled?: (task: HomeScheduledTaskView) => void;
  onOpenFinished?: (task: HomeFinishedTaskView) => void;
  onClose: () => void;
  onMessage: () => void;
  /** Where focus goes once the sheet has closed. */
  onCloseAutoFocus: (event: Event) => void;
}

/** One teammate's tasks: what needs you, new results, what is scheduled.
 *  A result seen before is under what they finished, not New. */
export function ExpertSheet({
  member,
  cards,
  scheduled,
  finished = [],
  handlers,
  onOpenWorking,
  onOpenScheduled,
  onOpenFinished,
  onClose,
  onMessage,
  onCloseAutoFocus,
}: Props) {
  const expert = member?.expert;
  const asks = cards.filter((card) => card.kind !== "result");
  const results = cards.filter(isNewResult);
  const working = workingRows(member);
  const isFree =
    !asks.length &&
    !results.length &&
    !scheduled.length &&
    !working.length &&
    !finished.length;
  const sheet = useSheetSide();

  return (
    <Sheet open={Boolean(member)} onOpenChange={(open) => !open && onClose()}>
      <SheetContent
        side={sheet.side}
        motion="still"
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
            {/* Rows reach 10 px past the sheet's edge, so their words line
                up with the title; the asks and headings sit in as far. */}
            <div className="-mx-3 flex min-h-0 flex-1 flex-col gap-6 overflow-y-auto px-0.5">
              {asks.map((card, index) => (
                <div
                  key={card.id}
                  className="mx-2.5 border-b border-separator pb-5 last:border-b-0"
                >
                  <AskCard
                    card={card}
                    handlers={handlers}
                    variant="compact"
                    hasPrimary={index === 0}
                  />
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
              {working.length ? (
                <SheetSection title="Working now">
                  {working.map((task) => (
                    <SheetRow
                      key={task.id}
                      expert={expert}
                      title={task.title}
                      line={task.line ?? WORKING}
                      onOpen={
                        onOpenWorking && task.sessionId
                          ? () => onOpenWorking(task)
                          : undefined
                      }
                    />
                  ))}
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
                      onOpen={
                        onOpenScheduled
                          ? () => onOpenScheduled(task)
                          : undefined
                      }
                    />
                  ))}
                </SheetSection>
              ) : null}
              {finished.length ? (
                <SheetSection title="Finished this week">
                  {finished.map((task) => (
                    <SheetRow
                      key={task.id}
                      expert={task.expert}
                      title={task.title}
                      line={task.line}
                      end={task.when}
                      onOpen={
                        onOpenFinished ? () => onOpenFinished(task) : undefined
                      }
                    />
                  ))}
                </SheetSection>
              ) : null}
              {isFree ? (
                <Text variant="body-md" tone="secondary" className="mx-2.5">
                  {`${expert.name} is free. Hand over a task below.`}
                </Text>
              ) : null}
            </div>
            <div className="border-t border-separator pt-4">
              <Button
                // The first ask's first button is the sheet's one primary
                // button.
                variant={asks.length ? "secondary" : "primary"}
                className="w-full"
                leadingIcon={BubbleChatIcon}
                aria-label={`Message ${expert.name}`}
                onClick={onMessage}
              >
                <span className="min-w-0 truncate">{`Message ${expert.name}`}</span>
              </Button>
            </div>
          </>
        ) : null}
      </SheetContent>
    </Sheet>
  );
}

const WORKING = "Working on it now";

/** What a working teammate works on: each task with what it is doing;
 *  where the tasks are not known, their line, else how much they have. */
function workingRows(member: HomeTeamMemberView | null): HomeWorkingTaskView[] {
  if (member?.working?.length) return member.working;
  const count = member?.counts?.working ?? 0;
  if (member?.state !== "working" && count === 0) return [];
  const title =
    member?.line ||
    (count > 1 ? `Working on ${count} tasks` : "Working on a task");
  return [{ id: "working", title, line: null }];
}
