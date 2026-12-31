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
function describeNeeds(providers: string[]) {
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
  if (waiting.some((name) => !name))
    return waiting.length === 1
      ? "A workflow waits for it."
      : `${waiting.length} workflows wait for it.`;
  return waiting.length === 2
    ? `${waiting[0]} and ${waiting[1]} wait for it.`
    : `${waiting[0]} waits for it.`;
}

/** "Nadia can connect it.", "Nadia or Lee can turn it on.": for somebody who
 *  can't. */
export function whoCan(
  adminNames: string[],
  what: "connect it" | "turn it on",
) {
  const names =
    adminNames.length === 0 || adminNames.length > 2
      ? "A team admin"
      : adminNames.join(" or ");
  return `${names} can ${what}.`;
}

function nameRoutines(titles: string[]) {
  return titles.length > 2
    ? `${titles.length} routines`
    : titles.map((title) => `“${title}”`).join(" and ");
}

/** "“Month end” uses it", or null where none does. */
export function whichRoutinesUseIt(titles: string[]) {
  if (titles.length === 0) return null;
  return `${nameRoutines(titles)} ${titles.length === 1 ? "uses" : "use"} it`;
}

/** "“Month end” can't use Google any more.", for the routines that lost a
 *  connection; `isBack` once the expert itself has it again. */
export function whatRoutinesLost(
  titles: string[] | null,
  service: string,
  isBack: boolean,
) {
  if (!titles)
    return `We couldn't check which routines used ${service}. They don't have it any more.`;
  if (isBack)
    return titles.length === 1
      ? `“${titles[0]}” doesn't have ${service} back.`
      : `${titles.length} routines don't have ${service} back.`;
  return `${nameRoutines(titles)} can't use ${service} any more.`;
}

interface NeedsArgs {
  needed: string[];
  /** The services the team or the organization has. */
  connected: string[];
  adminNames: string[];
  canChoose: boolean;
  canConnect: boolean;
}

/** "Needs Google", and for one service who can help with it, when the person
 *  can't. */
export function describeNeedsFor({
  needed,
  connected,
  adminNames,
  canChoose,
  canConnect,
}: NeedsArgs) {
  const needs = describeNeeds(needed);
  if (!needs || needed.length > 1) return needs;
  const isThere = connected.includes(needed[0]);
  if (isThere ? canChoose : canConnect) return needs;
  return `${needs}. ${whoCan(adminNames, isThere ? "turn it on" : "connect it")}`;
}
