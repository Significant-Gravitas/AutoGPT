import type { ExpertWorkflowRef } from "@/app/api/__generated__/models/expertWorkflowRef";
import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import { serviceLabelFromIcon } from "@/components/contextual/IntegrationsPanel/helpers";

/** The services an expert's workflows need that it can't use now. */
export function neededProviders(
  expert: Pick<TeamExpert, "workflows" | "connected_providers">,
) {
  const needed = expert.workflows.flatMap(
    (workflow) => workflow.integration_providers ?? [],
  );
  return [...new Set(needed)].filter(
    (provider) => !expert.connected_providers.includes(provider),
  );
}

/** "Needs Google", "Needs Google and Webflow", "Needs 3 connections". */
export function describeNeeds(providers: string[]) {
  if (providers.length === 0) return null;
  if (providers.length > 2) return `Needs ${providers.length} connections`;
  return `Needs ${providers.map(serviceLabelFromIcon).join(" and ")}`;
}

/** "Month end waits for it." */
export function whatWaits(workflows: ExpertWorkflowRef[], provider: string) {
  const waiting = workflows
    .filter((workflow) => workflow.integration_providers?.includes(provider))
    .map((workflow) => workflow.name);
  if (waiting.length > 2) return `${waiting.length} workflows wait for it.`;
  if (waiting.some((name) => !name)) return "A workflow waits for it.";
  return waiting.length === 2
    ? `${waiting[0]} and ${waiting[1]} wait for it.`
    : `${waiting[0]} waits for it.`;
}

/** "Nadia can connect it", "Nadia or Lee can connect it": for somebody who
 *  can't. */
export function whoCanConnect(adminNames: string[]) {
  const names =
    adminNames.length === 0 || adminNames.length > 2
      ? "A team admin"
      : adminNames.join(" or ");
  return `${names} can connect it.`;
}
