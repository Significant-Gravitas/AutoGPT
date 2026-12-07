import { SitrepItemData } from "../../types";

export function buildAutoPilotPrompt(item: SitrepItemData): string {
  // The workflow's name and run messages come from whoever published or ran
  // it, so the prompt names the workflow by its library ID only and lets the
  // assistant look everything else up through find_library_agent.
  const workflow = `my workflow with library workflow ID ${item.agentID}`;
  const idHint = ` Use find_library_agent with the exact agent_id ${item.agentID} to look it up.`;
  if (
    item.executionID &&
    (item.priority === "error" || item.priority === "warning")
  ) {
    return `What went wrong in run ${item.executionID} of ${workflow}? Use view_agent_output with this execution_id and show_execution_details=true to investigate the error and tell me what to fix.${idHint}`;
  }
  switch (item.priority) {
    case "error":
      return `What went wrong in the last run of ${workflow}? Check the logs and tell me what to fix.${idHint}`;
    case "running":
      return `Give me a status update on the current run of ${workflow}. What has it found so far?${idHint}`;
    case "stale":
      return `Tell me about ${workflow}. It hasn't run recently. Should I keep it or update and re-run it?${idHint}`;
    case "warning":
      return `The last run of ${workflow} finished with errors. Which step failed, why, and how do I fix it?${idHint}`;
    case "success":
      return `Show me what ${workflow} found in its last run. Summarize the results and any key takeaways.${idHint}`;
    case "listening":
      return `What is ${workflow} listening for? Give me a summary of its trigger configuration.${idHint}`;
    case "scheduled":
      return `When is ${workflow} scheduled to run next?${idHint}`;
    case "idle":
      return `Tell me about ${workflow}. It has been idle. Should I keep it or update and re-run it?${idHint}`;
  }
}
