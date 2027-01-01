import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import type { ExpertWorkflowRef } from "@/app/api/__generated__/models/expertWorkflowRef";
import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import type { SharedCredentialMeta } from "@/app/api/__generated__/models/sharedCredentialMeta";
import { serviceLabelFromIcon } from "@/components/contextual/IntegrationsPanel/helpers";
import {
  NAMES,
  gapsIn,
  namesOf,
} from "@/components/contextual/SharedConnections/google-parts";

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

/** "Needs Google", "Needs Google Calendar and Webflow", "Needs 3
 *  connections". */
function describeNeeds(names: string[]) {
  if (names.length === 0) return null;
  if (names.length > 2) return `Needs ${names.length} connections`;
  return `Needs ${names.join(" and ")}`;
}

export function thatUse(workflows: ExpertWorkflowRef[], provider: string) {
  return workflows.filter((workflow) =>
    workflow.integration_providers?.includes(provider),
  );
}

/** "Month end waits for it.", of the workflows that do. */
export function whatWaits(workflows: ExpertWorkflowRef[], what: "it" | "them") {
  const waiting = workflows.map((workflow) => workflow.name);
  if (waiting.length > 2)
    return `${waiting.length} workflows wait for ${what}.`;
  if (waiting.some((name) => !name))
    return waiting.length === 1
      ? `A workflow waits for ${what}.`
      : `${waiting.length} workflows wait for ${what}.`;
  return waiting.length === 2
    ? `${waiting[0]} and ${waiting[1]} wait for ${what}.`
    : `${waiting[0]} waits for ${what}.`;
}

/** "Nadia can connect it.", "Nadia or Lee can turn it on.": for somebody who
 *  can't. */
export function whoCan(
  adminNames: string[],
  what:
    | "connect it"
    | "turn it on"
    | "connect another Google account that allows everything",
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

interface LostArgs {
  expertName: string;
  titles: string[] | null;
  service: string;
  isBack: boolean;
}

/** "“Month end” can't use Google any more.", for the routines that lost a
 *  connection; `isBack` once the expert itself has it again. */
export function whatRoutinesLost({
  expertName,
  titles,
  service,
  isBack,
}: LostArgs) {
  if (!titles)
    return `Any of ${expertName}'s routines that used ${service} can't use it any more. We couldn't check which ones.`;
  if (isBack)
    return titles.length === 1
      ? `“${titles[0]}” doesn't have ${service} back.`
      : `${titles.length} routines don't have ${service} back.`;
  return `${nameRoutines(titles)} can't use ${service} any more.`;
}

interface NeedsArgs {
  expert: Pick<TeamExpert, "workflows" | "connected_providers">;
  /** What the team and the organization have. */
  connected: SharedCredentialMeta[];
  /** What of it the expert uses; null while that isn't known. */
  used: SharedCredentialMeta[] | null;
  adminNames: string[];
  canChoose: boolean;
  canConnect: boolean;
  /** The plan has stopped, so nobody can help for now. */
  isStopped: boolean;
}

/** "Needs Google", "Needs Google Calendar", and for one of them who can help
 *  with it, when the person can't. */
export function describeNeedsFor({
  expert,
  connected,
  used,
  adminNames,
  canChoose,
  canConnect,
  isStopped,
}: NeedsArgs) {
  const services = neededProviders(expert);
  const gaps = gapsIn(expert.workflows, used ?? []);
  const parts = namesOf(gaps.flatMap((gap) => gap.parts));
  const needs = describeNeeds([
    ...(parts.length > 0 ? [NAMES.format(parts)] : []),
    ...services.map(serviceLabelFromIcon),
  ]);
  if (!needs || services.length + parts.length > 1) return needs;
  const isThere =
    parts.length > 0
      ? gapsIn(expert.workflows, connected).length === 0
      : connected.some(({ provider }) => provider === services[0]);
  if (isStopped || (isThere ? canChoose : canConnect)) return needs;
  return `${needs}. ${whoCan(adminNames, isThere ? "turn it on" : "connect it")}`;
}

/** Why turning one off can't be undone for now: a phone shows no tooltip on the
 *  switch. */
export function whenItCanComeBack(
  plan: OrgPlanResponse["state"],
  orgName: string,
) {
  const until =
    plan === "ended"
      ? "the plan is renewed"
      : plan === "canceled"
        ? `${orgName} has a plan again`
        : `${orgName} has a plan`;
  return `It can't be turned back on until ${until}.`;
}
