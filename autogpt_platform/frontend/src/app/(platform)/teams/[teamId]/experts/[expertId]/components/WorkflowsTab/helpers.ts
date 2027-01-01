import type { ExpertWorkflowRef } from "@/app/api/__generated__/models/expertWorkflowRef";

export function getWorkflowName(workflow: ExpertWorkflowRef) {
  return workflow.name ?? "Unnamed workflow";
}
