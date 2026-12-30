import type { TeamExpertRoutine } from "@/app/api/__generated__/models/teamExpertRoutine";
import { Switch } from "@/components/atoms/Switch/Switch";

import type { Manage } from "../useRoutineManaging";

interface Props {
  routine: TeamExpertRoutine;
  manage: Manage;
}

/** Off acts at once. On asks first, and not once the plan has ended. */
export function RoutineSwitch({ routine, manage }: Props) {
  return (
    <Switch
      checked={routine.enabled}
      disabled={
        manage.requests.isPending || (manage.isReadOnly && !routine.enabled)
      }
      aria-label={`${routine.title} is on`}
      onCheckedChange={() => manage.toggle(routine)}
    />
  );
}
