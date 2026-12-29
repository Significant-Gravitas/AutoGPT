import { Expert } from "@/app/api/__generated__/models/expert";

// A select item cannot have an empty value.
export const NO_WORKFLOW = "none";

export function workflowOptions(workflows: Expert["workflows"]) {
  return [
    { value: NO_WORKFLOW, label: "None" },
    // One with no library agent has nothing to run, and the API refuses it.
    ...workflows
      .filter((workflow) => workflow.library_agent_id)
      .map((workflow) => ({
        value: workflow.id,
        label: workflow.name ?? "Untitled workflow",
      })),
  ];
}
