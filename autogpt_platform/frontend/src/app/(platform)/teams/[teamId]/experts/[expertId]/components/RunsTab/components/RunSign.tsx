import {
  Alert02Icon,
  CheckmarkCircle02Icon,
  Loading03Icon,
} from "@hugeicons/core-free-icons";

import { Icon } from "@/components/atoms/Icon/Icon";

import type { Run } from "../../../useTeamRuns";

/** How a run went. The words beside it say the same. */
export function RunSign({ run }: { run: Run }) {
  if (run.status === "succeeded") {
    return <Icon icon={CheckmarkCircle02Icon} size={16} tone="success" />;
  }
  if (run.status === "failed") {
    return <Icon icon={Alert02Icon} size={16} tone="warning" />;
  }
  return <Icon icon={Loading03Icon} size={16} tone="muted" spin />;
}
