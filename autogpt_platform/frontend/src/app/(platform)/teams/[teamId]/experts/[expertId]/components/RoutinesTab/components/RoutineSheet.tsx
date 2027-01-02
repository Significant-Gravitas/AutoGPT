import { ArrowRight01Icon, PencilEdit02Icon } from "@hugeicons/core-free-icons";
import { useRef, useState } from "react";

import { ReadOnlyReasonTooltip } from "@/components/atoms/Tooltip/ReadOnlyReasonTooltip";
import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import { IntegrationIcons } from "@/app/(platform)/experts/components/ExpertTeamCard/components/IntegrationIcons";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import {
  Sheet,
  SheetContent,
  SheetTitle,
} from "@/components/molecules/Sheet/Sheet";
import { isLargeScreen, useBreakpoint } from "@/lib/hooks/useBreakpoint";

import { sayWhen } from "@/services/experts/reader-dates";
import { useTeamExpertTab } from "../../../useTeamExpertTab";
import { useLastRun } from "../../../useTeamRuns";
import { sayLastRun } from "../../RunsTab/helpers";
import { listServices, nameService } from "../services";
import type { Manage } from "../useRoutineManaging";
import type { ShownRoutine } from "../useRoutinesTab";
import { Part } from "./Part";
import { RoutineSwitch } from "./RoutineSwitch";

interface Props {
  /** Null while none is open. */
  shown: ShownRoutine | null;
  expert: TeamExpert;
  timeZone: string;
  /** Only once the connections couldn't be read. */
  onRetryConnections?: () => void;
  /** Null for somebody who only reads. */
  manage: Manage | null;
  onClose: () => void;
}

/** A routine, opened: from the side on a computer, from the bottom on a phone. */
export function RoutineSheet({
  shown,
  expert,
  timeZone,
  onRetryConnections,
  manage,
  onClose,
}: Props) {
  // The row that opened it, which has the keyboard again afterwards.
  const opener = useRef<HTMLElement | null>(null);
  const isLarge = isLargeScreen(useBreakpoint());
  // What was open stays drawn while it slides away.
  const [last, setLast] = useState(shown);
  if (shown && shown.routine.id !== last?.routine.id) {
    setLast(shown);
  }
  const drawn = shown ?? last;
  if (!drawn) return null;

  const title = drawn.routine.title;
  const content = (
    <RoutineDetails
      shown={drawn}
      expert={expert}
      timeZone={timeZone}
      onRetryConnections={onRetryConnections}
      manage={manage}
    />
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
        onOpenAutoFocus={() => {
          const { activeElement } = document;
          opener.current =
            activeElement instanceof HTMLElement ? activeElement : null;
        }}
        onCloseAutoFocus={(event) => {
          event.preventDefault();
          opener.current?.focus();
        }}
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
  onRetryConnections?: () => void;
  manage: Manage | null;
}

function RoutineDetails({
  shown,
  expert,
  timeZone,
  onRetryConnections,
  manage,
}: DetailsProps) {
  const expertName = expert.name;
  const { routine, words, uses } = shown;
  const asksRef = useRef<HTMLElement>(null);
  return (
    <div className="flex flex-col gap-6">
      <div className="flex flex-col gap-1">
        <div className="flex items-center gap-2">
          {manage && words.isSwitchable ? (
            <RoutineSwitch
              routine={routine}
              manage={manage}
              onAsk={() => {
                asksRef.current?.scrollIntoView?.({ block: "nearest" });
                asksRef.current?.focus({ preventScroll: true });
              }}
            />
          ) : null}
          <Text variant="body" tone="secondary">
            <Text as="span" variant="body" weight="medium" tone="primary">
              {words.state}
            </Text>
            {` · ${words.times}`}
          </Text>
        </div>
        {words.responsibility ? (
          <Text
            variant="small"
            tone={words.isStopped ? "warning" : "secondary"}
          >
            {words.responsibility}
          </Text>
        ) : null}
        {manage && words.isStopped ? (
          <div className="mt-1 flex">
            <ReadOnlyReasonTooltip reason={manage.offReason}>
              <Button
                variant="secondary"
                size="small"
                disabled={manage.offReason !== null}
                onClick={() => manage.takeOver(routine.id)}
              >
                Take it over
              </Button>
            </ReadOnlyReasonTooltip>
          </div>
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
        {uses === null && onRetryConnections ? (
          <div role="alert" className="flex flex-wrap items-center gap-3">
            <Text variant="body" tone="secondary">
              Couldn&apos;t load {expertName}&apos;s connections.
            </Text>
            <Button
              variant="secondary"
              size="small"
              onClick={onRetryConnections}
            >
              Try again
            </Button>
          </div>
        ) : uses === null ? (
          <Skeleton className="h-6 w-40 rounded-md" />
        ) : uses.length === 0 ? (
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
        <Part title="Before it can be switched on" ref={asksRef}>
          <ul className="flex list-disc flex-col gap-1 pl-5">
            {routine.asks.map((question) => (
              <Text as="li" key={question} variant="body" tone="secondary">
                {question}
              </Text>
            ))}
          </ul>
          {manage ? (
            <Text variant="small" tone="muted">
              Change the instructions or the time to answer them.
            </Text>
          ) : null}
        </Part>
      ) : null}
      <ItsRuns expert={expert} routineID={routine.id} timeZone={timeZone} />
      {manage ? (
        <div className="flex justify-end gap-2">
          <Button
            variant="secondary"
            size="small"
            tone="danger"
            disabled={manage.requests.isPending(routine.id)}
            onClick={() => manage.remove(routine.id)}
          >
            Remove
          </Button>
          <Button
            variant="secondary"
            size="small"
            leadingIcon={PencilEdit02Icon}
            disabled={manage.requests.isPending(routine.id)}
            onClick={() => manage.change(routine.id)}
          >
            Change
          </Button>
        </div>
      ) : null}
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
              ? sayLastRun(
                  last,
                  sayWhen(new Date(last.started_at), { timeZone }),
                )
              : "Has not run yet"}
          </Text>
        ) : null}
      </span>
      <Icon icon={ArrowRight01Icon} size={16} tone="muted" />
    </button>
  );
}
