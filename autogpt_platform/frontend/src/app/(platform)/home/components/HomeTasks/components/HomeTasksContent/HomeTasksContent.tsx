import type { ReactNode } from "react";
import { Text } from "@/components/atoms/Text/Text";
import type { HomeTasksView } from "../../types";
import type { HomeTasksCallbacks } from "../../handlerTypes";
import { Confirmation } from "../Confirmation/Confirmation";
import { ExpertSheet } from "../ExpertSheet/ExpertSheet";
import { HomeLead } from "../HomeLead/HomeLead";
import { HomeSections } from "../HomeSections/HomeSections";
import { TaskListSheet } from "../TaskListSheet/TaskListSheet";
import { WorkLinks } from "../TaskListSheet/WorkLinks";
import { TeamRow } from "../TeamRow/TeamRow";
import { useHomeTasksContent } from "./useHomeTasksContent";

interface Props {
  view: HomeTasksView;
  callbacks: HomeTasksCallbacks;
  /** What else needs the customer (the old Home's rows), under Needs you's
   *  card. */
  attention?: ReactNode;
}

/** Home under the message box: the heading that sums it up, what leads
 *  (the receipt, the first visit's starters, a quiet day's idea), the four
 *  sections, then the team. */
export function HomeTasksContent({ view, callbacks, attention }: Props) {
  const home = useHomeTasksContent(view, callbacks);
  const { queue, sheets, lists, receipt } = home;

  return (
    <div>
      <header className="px-0.5">
        <Text
          id={home.headingId}
          tabIndex={-1}
          as="h2"
          variant="h4"
          tone="primary"
        >
          {home.heading.title}
        </Text>
        <Text variant="body-md" tone="secondary" className="mt-0.5 text-pretty">
          {home.heading.line}
        </Text>
      </header>
      <Confirmation
        confirmation={home.trial.confirmation ?? queue.confirmation}
      />
      <HomeLead
        view={view}
        callbacks={callbacks}
        trial={home.trial}
        showStarter={home.showStarter}
        showIdea={home.showIdea}
        waiting={queue.decisions.length}
        working={home.working}
        onSeeAllFinished={sheets.openFinished}
        onSeeAllScheduled={sheets.openScheduled}
      />
      <HomeSections
        queue={queue}
        current={home.current}
        isBehindReceipt={Boolean(receipt)}
        attention={attention}
        attentionCount={view.attentionCount ?? 0}
        inMotion={home.inMotion}
        scheduled={view.scheduled}
        callbacks={callbacks}
        onResultShown={home.reportShown}
        stepProps={home.stepProps}
      />
      <TeamRow team={home.team} onOpenMember={sheets.openMember} />
      {home.showStarter ? null : (
        <WorkLinks
          // The receipt lists the work itself, except below 580 px; Every
          // week lists the repeats once the receipt is set aside.
          className={receipt ? "@min-[580px]:hidden" : undefined}
          finished={lists.finished.count}
          scheduled={receipt ? lists.scheduled.count : 0}
          period={receipt ? "trial" : "week"}
          onOpenFinished={sheets.openFinished}
          onOpenScheduled={sheets.openScheduled}
        />
      )}
      <ExpertSheet
        member={sheets.member}
        cards={sheets.memberCards}
        scheduled={sheets.memberScheduled}
        finished={sheets.memberFinished}
        handlers={queue.sheetHandlers}
        onOpenWorking={callbacks.onOpenWorkingTask}
        onOpenScheduled={callbacks.onOpenScheduledTask}
        onOpenFinished={callbacks.onOpenFinishedTask}
        onClose={sheets.closeMember}
        onMessage={sheets.messageMember}
        onCloseAutoFocus={sheets.giveFocusBack}
      />
      <TaskListSheet
        {...lists.finished.sheet}
        isOpen={sheets.isFinishedOpen}
        onOpenChange={sheets.setIsFinishedOpen}
        onCloseAutoFocus={sheets.giveFocusBack}
        onOpenRow={callbacks.onOpenFinishedTask}
      />
      <TaskListSheet
        {...lists.scheduled.sheet}
        isOpen={sheets.isScheduledOpen}
        onOpenChange={sheets.setIsScheduledOpen}
        onCloseAutoFocus={sheets.giveFocusBack}
        onOpenRow={callbacks.onOpenScheduledTask}
      />
    </div>
  );
}
