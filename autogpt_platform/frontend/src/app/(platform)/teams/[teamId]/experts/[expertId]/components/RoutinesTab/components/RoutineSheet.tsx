import { ArrowRight01Icon } from "@hugeicons/core-free-icons";
import { type ReactNode, useState } from "react";

import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import { IntegrationIcons } from "@/app/(platform)/experts/components/ExpertTeamCard/components/IntegrationIcons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import {
  Sheet,
  SheetContent,
  SheetTitle,
} from "@/components/molecules/Sheet/Sheet";
import { isLargeScreen, useBreakpoint } from "@/lib/hooks/useBreakpoint";

import { sayWhen } from "../../../dates";
import { useTeamExpertTab } from "../../../useTeamExpertTab";
import { useLastRun } from "../../../useTeamRuns";
import { listServices, nameService } from "../services";
import type { ShownRoutine } from "../useRoutinesTab";

interface Props {
  /** Null while none is open. */
  shown: ShownRoutine | null;
  expert: TeamExpert;
  timeZone: string;
  onClose: () => void;
}

/** A routine, opened: from the side on a computer, from the bottom on a phone. */
export function RoutineSheet({ shown, expert, timeZone, onClose }: Props) {
  const isLarge = isLargeScreen(useBreakpoint());
  // What was open stays drawn while it slides away.
  const [last, setLast] = useState(shown);
  if (shown && shown !== last && shown.routine.id !== last?.routine.id) {
    setLast(shown);
  }
  const drawn = shown ?? last;
  if (!drawn) return null;

  const title = drawn.routine.title;
  const content = (
    <RoutineDetails shown={drawn} expert={expert} timeZone={timeZone} />
  );
  const isOpen = shown !== null;
  const setIsOpen = (next: boolean) => {
    if (!next) onClose();
  };

  if (!isLarge) {
    return (
      <Dialog title={title} controlled={{ isOpen, set: setIsOpen }}>
        <Dialog.Content>{content}</Dialog.Content>
      </Dialog>
    );
  }
  return (
    <Sheet open={isOpen} onOpenChange={setIsOpen}>
      <SheetContent
        aria-describedby={undefined}
        className="w-full overflow-y-auto sm:max-w-[30rem]"
      >
        <SheetTitle asChild>
          <Text as="h2" variant="h5" className="mr-8 mb-3 break-words">
            {title}
          </Text>
        </SheetTitle>
        {content}
      </SheetContent>
    </Sheet>
  );
}

interface DetailsProps {
  shown: ShownRoutine;
  expert: TeamExpert;
  timeZone: string;
}

function RoutineDetails({ shown, expert, timeZone }: DetailsProps) {
  const expertName = expert.name;
  const { routine, words, uses } = shown;
  return (
    <div className="flex flex-col gap-6">
      <div className="flex flex-col gap-1">
        <Text variant="body" tone="secondary">
          <Text as="span" variant="body" weight="medium" tone="primary">
            {words.state}
          </Text>
          {` · ${words.times}`}
        </Text>
        {words.responsibility ? (
          <Text
            variant="small"
            tone={words.isStopped ? "warning" : "secondary"}
          >
            {words.responsibility}
          </Text>
        ) : null}
        {routine.from_roster ? (
          <Text variant="small" tone="secondary">
            Came with {expertName}
          </Text>
        ) : null}
      </div>
      <Part title="What it does">
        <Text variant="body" tone="secondary" className="whitespace-pre-line">
          {routine.prompt}
        </Text>
      </Part>
      <Part title="What it may use">
        {uses.length === 0 ? (
          <Text variant="body" tone="secondary">
            No connection
          </Text>
        ) : (
          <ul className="flex flex-col gap-2">
            {uses.map((connection) => (
              <li key={connection.id} className="flex items-center gap-2">
                <IntegrationIcons
                  expertName={expertName}
                  providers={listServices([connection])}
                  isTeams
                />
                <Text as="span" variant="body" weight="medium" tone="primary">
                  {nameService(connection)}
                </Text>
                <Text
                  as="span"
                  variant="small"
                  tone="secondary"
                  className="min-w-0 truncate"
                >
                  {connection.title}
                </Text>
              </li>
            ))}
          </ul>
        )}
      </Part>
      {routine.asks.length > 0 ? (
        <Part title="Before it can be switched on">
          <ul className="flex list-disc flex-col gap-1 pl-5">
            {routine.asks.map((question) => (
              <Text as="li" key={question} variant="body" tone="secondary">
                {question}
              </Text>
            ))}
          </ul>
        </Part>
      ) : null}
      <ItsRuns expert={expert} routineID={routine.id} timeZone={timeZone} />
    </div>
  );
}

interface ItsRunsProps {
  expert: TeamExpert;
  routineID: string;
  timeZone: string;
}

/** When it last ran, and the way to its runs. */
function ItsRuns({ expert, routineID, timeZone }: ItsRunsProps) {
  const { openTab } = useTeamExpertTab();
  const { data: runs } = useLastRun(expert, routineID);
  const last = runs?.[0];
  return (
    <button
      type="button"
      onClick={() => openTab("runs", { routine: routineID })}
      className="flex items-center justify-between gap-3 rounded-xl border border-border-base px-4 py-3 text-left transition-colors outline-none hover:bg-surface-muted focus-visible:ring-2 focus-visible:ring-focus"
    >
      <span className="flex flex-col">
        <Text as="span" variant="body" weight="medium" tone="primary">
          Its runs
        </Text>
        {runs ? (
          <Text as="span" variant="small" tone="secondary">
            {last
              ? `Last ran ${sayWhen(new Date(last.started_at), { timeZone })}`
              : "Has not run yet"}
          </Text>
        ) : null}
      </span>
      <Icon icon={ArrowRight01Icon} size={16} tone="muted" />
    </button>
  );
}

function Part({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="flex flex-col gap-1.5">
      <Text as="h3" variant="body" weight="medium" tone="primary">
        {title}
      </Text>
      {children}
    </section>
  );
}
