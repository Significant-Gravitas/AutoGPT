import { ReadOnlyReasonTooltip } from "@/components/atoms/Tooltip/ReadOnlyReasonTooltip";
import type { TeamExpertRoutine } from "@/app/api/__generated__/models/teamExpertRoutine";
import { Switch } from "@/components/atoms/Switch/Switch";

import type { Manage } from "../useRoutineManaging";

interface Props {
  routine: TeamExpertRoutine;
  manage: Manage;
  /** Where it is opened, and its questions stand already: a press leads to them. */
  onAsk?: () => void;
}

/** Off acts at once. On asks first, and not once the plan has stopped. */
export function RoutineSwitch({ routine, manage, onAsk }: Props) {
  const reason = routine.enabled ? null : manage.offReason;
  return (
    <ReadOnlyReasonTooltip reason={reason}>
      <Switch
        checked={routine.enabled}
        disabled={manage.requests.isPending(routine.id) || reason !== null}
        aria-label={routine.title}
        onCheckedChange={() =>
          onAsk && routine.asks.length > 0 && !routine.enabled
            ? onAsk()
            : manage.toggle(routine, onAsk !== undefined)
        }
      />
    </ReadOnlyReasonTooltip>
  );
}
