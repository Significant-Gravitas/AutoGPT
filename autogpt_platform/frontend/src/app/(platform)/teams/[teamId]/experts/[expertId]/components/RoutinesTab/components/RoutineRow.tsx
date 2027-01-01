import { RepeatIcon } from "@hugeicons/core-free-icons";

import { IntegrationIcons } from "@/app/(platform)/experts/components/ExpertTeamCard/components/IntegrationIcons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";

import type { Manage } from "../useRoutineManaging";
import type { ShownRoutine } from "../useRoutinesTab";
import { listServices } from "../services";
import { RoutineSwitch } from "./RoutineSwitch";

interface Props {
  shown: ShownRoutine;
  expertName: string;
  /** Null for somebody who only reads. */
  manage: Manage | null;
  onOpen: () => void;
}

/** One routine: a press anywhere opens it. */
export function RoutineRow({ shown, expertName, manage, onOpen }: Props) {
  const { routine, words, uses } = shown;
  // One that is on and doesn't run says so in the switch's place, and so does one
  // that has run its single time.
  const hasSwitch = manage !== null && words.isSwitchable;
  return (
    <li className="flex items-center">
      <button
        type="button"
        onClick={onOpen}
        className="flex min-w-0 flex-1 items-center gap-3 px-4 py-3 text-left transition-colors outline-none hover:bg-surface-muted focus-visible:ring-2 focus-visible:ring-focus focus-visible:ring-inset"
      >
        <span className="flex size-9 shrink-0 items-center justify-center rounded-lg border border-border-base">
          <Icon icon={RepeatIcon} size={16} tone="muted" />
        </span>
        <span className="flex min-w-0 flex-1 flex-col">
          <Text
            as="span"
            variant="body"
            weight="medium"
            tone="primary"
            className="truncate"
          >
            {routine.title}
          </Text>
          <Text as="span" variant="small" tone="secondary">
            {words.times}
            {words.note ? (
              <>
                {" · "}
                <Text
                  as="span"
                  variant="small"
                  tone={words.isStopped ? "warning" : "inherit"}
                >
                  {words.note}
                </Text>
              </>
            ) : null}
          </Text>
        </span>
        <span className="hidden sm:flex">
          <IntegrationIcons
            expertName={expertName}
            providers={listServices(uses ?? [])}
            isTeams
          />
        </span>
        {hasSwitch ? null : (
          <Text
            as="span"
            variant="small"
            weight="medium"
            tone={
              words.isStopped
                ? "warning"
                : routine.enabled
                  ? "primary"
                  : "muted"
            }
            className="shrink-0"
          >
            {words.state}
          </Text>
        )}
      </button>
      {hasSwitch ? (
        <span className="flex shrink-0 py-3 pr-4 pl-1">
          <RoutineSwitch routine={routine} manage={manage} />
        </span>
      ) : null}
    </li>
  );
}
