import { ReadOnlyReasonTooltip } from "@/app/(platform)/library/agents/[id]/components/NewAgentLibraryView/components/ReadOnlyReasonTooltip";
import type { TeamExpertRoutine } from "@/app/api/__generated__/models/teamExpertRoutine";
import { Switch } from "@/components/atoms/Switch/Switch";

import type { Manage } from "../useRoutineManaging";

interface Props {
  routine: TeamExpertRoutine;
  manage: Manage;
}

/** Off acts at once. On asks first, and not once the plan has stopped. */
export function RoutineSwitch({ routine, manage }: Props) {
  const reason = routine.enabled ? null : manage.offReason;
  return (
    <ReadOnlyReasonTooltip reason={reason}>
      <Switch
        checked={routine.enabled}
        disabled={manage.requests.isPending || reason !== null}
        aria-label={`${routine.title} is on`}
        onCheckedChange={() => manage.toggle(routine)}
      />
    </ReadOnlyReasonTooltip>
  );
}
