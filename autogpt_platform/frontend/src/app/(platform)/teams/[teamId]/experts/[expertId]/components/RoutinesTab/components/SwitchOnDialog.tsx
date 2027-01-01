import type { TeamExpertConnection } from "@/app/api/__generated__/models/teamExpertConnection";
import type { TeamExpertRoutine } from "@/app/api/__generated__/models/teamExpertRoutine";
import { Button } from "@/components/atoms/Button/Button";
import { ReadOnlyReasonTooltip } from "@/components/atoms/Tooltip/ReadOnlyReasonTooltip";
import { NewTimeField } from "@/app/(platform)/experts/components/NewTimeField";
import type { ReaderTimeZone } from "@/services/experts/useReaderTimeZone";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { RoutineNotice } from "@/components/molecules/RoutineNotice/RoutineNotice";

import { sayRemoved } from "../services";
import type { RoutineRequests } from "../useRoutineRequests";
import type { ShownRoutine } from "../useRoutinesTab";
import { useSwitchOn } from "../useSwitchOn";
import { AsItIsNow } from "./ChangeLine";
import { ConnectionTick } from "./ConnectionTick";
import { Instructions } from "./Instructions";
import { Part } from "./Part";

interface Props {
  shown: ShownRoutine;
  expertName: string;
  /** What the expert may use. Null while it loads, and when that failed. */
  connections: TeamExpertConnection[] | null;
  isConnectionsError: boolean;
  /** Of one that is on with nobody responsible: it keeps what it may use. */
  isTakeOver: boolean;
  zone: ReaderTimeZone;
  /** Why it can't be done now: the plan has stopped, maybe since this opened. */
  offReason: string | null;
  requests: RoutineRequests;
  onClose: () => void;
  /** On, with another choice than the notice here was about. */
  onNewNotice: (routine: TeamExpertRoutine, notice: string) => void;
}

/** Before a routine runs on somebody's usage: what it does, what it may use and
 *  what they take on. */
export function SwitchOnDialog({
  shown,
  expertName,
  connections,
  isConnectionsError,
  isTakeOver,
  zone,
  offReason,
  requests,
  onClose,
  onNewNotice,
}: Props) {
  const { routine, words } = shown;
  const isLoading = !isTakeOver && connections === null && !isConnectionsError;
  const {
    ticked,
    tick,
    isOtherChoice,
    removed,
    time,
    line,
    isStandingOther,
    switchOn,
  } = useSwitchOn({
    routine,
    connections,
    isTakeOver,
    timeZone: zone.known,
    requests,
    onClose,
    onNewNotice,
  });

  return (
    <Dialog
      title={
        isTakeOver
          ? `Take over “${routine.title}”?`
          : `Switch on “${routine.title}”?`
      }
      className="max-w-[34rem] min-w-0"
      controlled={{
        isOpen: true,
        set: (open) => {
          if (!open) onClose();
        },
      }}
    >
      <Dialog.Content>
        <div className="flex flex-col gap-5">
          {line ? (
            <Text variant="body" weight="medium" role="status">
              {line}
            </Text>
          ) : null}
          {isStandingOther ? <AsItIsNow shown={shown} /> : null}
          <Part title="What it does">
            <Instructions text={routine.prompt} />
            <Text variant="small" tone="muted">
              {words.times}
            </Text>
          </Part>
          {isTakeOver ? null : (
            <Part title="What it may use">
              {isLoading ? <Skeleton className="h-11 w-full" /> : null}
              {connections && connections.length > 0 ? (
                <ul className="divide-y divide-separator">
                  {connections.map((connection) => (
                    <ConnectionTick
                      key={connection.id}
                      connection={connection}
                      expertName={expertName}
                      isTicked={ticked.includes(connection.id ?? "")}
                      onChange={() => tick(connection.id ?? "")}
                    />
                  ))}
                </ul>
              ) : null}
              {removed.map((connection) => (
                <Text
                  key={connection.id}
                  variant="small"
                  tone="warning"
                  role="status"
                >
                  {sayRemoved(connection, expertName)}
                </Text>
              ))}
              {connections?.length === 0 ? (
                <Text variant="small" tone="muted">
                  {expertName} can use no connection yet. Choose them on the
                  Connections tab.
                </Text>
              ) : null}
              {connections === null && isConnectionsError ? (
                <Text variant="small" tone="muted">
                  Couldn&apos;t load {expertName}&apos;s connections. The
                  routine keeps what it had.
                </Text>
              ) : null}
            </Part>
          )}
          {isOtherChoice || routine.notice ? (
            <Part title="What you take on">
              {isOtherChoice ? (
                <Text variant="body" tone="secondary">
                  This note is for what was ticked before. The one for your
                  choice shows once it is on, and you can switch it off there.
                </Text>
              ) : null}
              {routine.notice ? (
                <RoutineNotice notice={routine.notice} />
              ) : null}
            </Part>
          ) : null}
          {time.isNeeded ? (
            <NewTimeField
              id={`new-time-${routine.id}`}
              field={time.field}
              zone={zone}
            />
          ) : null}
        </div>
        <Dialog.Footer>
          <Button variant="secondary" size="small" onClick={onClose}>
            Not now
          </Button>
          <ReadOnlyReasonTooltip reason={offReason}>
            <Button
              size="small"
              disabled={isLoading || !time.isReady || offReason !== null}
              loading={requests.isPending(routine.id)}
              onClick={switchOn}
            >
              {isTakeOver ? "Take it over" : "Switch it on"}
            </Button>
          </ReadOnlyReasonTooltip>
        </Dialog.Footer>
      </Dialog.Content>
    </Dialog>
  );
}
