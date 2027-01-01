import type { GraphModel } from "@/app/api/__generated__/models/graphModel";

const PERSONAL_ORGANIZATION = "__personal__";
const ORGANIZATION_HOME = "__org_home__";

interface BuilderHrefOptions {
  graphId?: string | null;
  graphVersion?: number | string | null;
  executionId?: string | null;
  view?: string | null;
  /** Opens with the run dialog open. It never starts the run: that is the
   *  person's own press. */
  opensRunDialog?: boolean;
  organizationId: string | null;
  teamId: string | null;
}

export interface BuilderTenantScope {
  organizationId: string | null;
  teamId: string | null;
}

export function getBuilderHref({
  graphId,
  graphVersion,
  executionId,
  view,
  opensRunDialog = false,
  organizationId,
  teamId,
}: BuilderHrefOptions): string {
  const params = new URLSearchParams();
  if (graphId) params.set("flowID", graphId);
  if (graphVersion !== null && graphVersion !== undefined) {
    params.set("flowVersion", String(graphVersion));
  }
  if (executionId) params.set("flowExecutionID", executionId);
  if (view) params.set("view", view);
  if (opensRunDialog) params.set("run", "true");
  const scope = encodeBuilderTenantScope({ organizationId, teamId });
  params.set("organizationId", scope.organizationId);
  params.set("teamId", scope.teamId);
  return `/build?${params.toString()}`;
}

/** The builder's address for a place, which `decodeBuilderTenantScope` reads. */
function encodeBuilderTenantScope({
  organizationId,
  teamId,
}: BuilderTenantScope) {
  return {
    organizationId: organizationId ?? PERSONAL_ORGANIZATION,
    teamId: teamId ?? ORGANIZATION_HOME,
  };
}

/** What the builder's address says once a new workflow is made. Its place too:
 *  the builder may have opened elsewhere, and the server finds a workflow's
 *  chat only in the exact place the workflow is in. */
export function getNewWorkflowParams({
  id,
  version,
  organization_id,
  team_id,
}: Pick<GraphModel, "id" | "version" | "organization_id" | "team_id">) {
  return {
    flowID: id,
    flowVersion: version,
    ...(organization_id
      ? encodeBuilderTenantScope({
          organizationId: organization_id,
          teamId: team_id ?? null,
        })
      : {}),
  };
}

export function decodeBuilderTenantScope(
  organizationId: string | null,
  teamId: string | null,
): BuilderTenantScope | null {
  if (organizationId === null && teamId === null) return null;
  return {
    organizationId:
      organizationId === PERSONAL_ORGANIZATION ? null : organizationId,
    teamId: teamId === ORGANIZATION_HOME ? null : teamId,
  };
}

export function getCopilotHref(
  sessionId: string,
  organizationId: string | null,
  teamId: string | null,
): string {
  return `/copilot?${getSessionParams(sessionId, organizationId, teamId)}`;
}

export function getHomeSessionHref(
  sessionId: string,
  organizationId: string | null,
  teamId: string | null,
): string {
  return `/home?${getSessionParams(sessionId, organizationId, teamId)}`;
}

function getSessionParams(
  sessionId: string,
  organizationId: string | null,
  teamId: string | null,
): string {
  const params = new URLSearchParams({ sessionId });
  params.set("organizationId", organizationId ?? PERSONAL_ORGANIZATION);
  params.set("teamId", teamId ?? ORGANIZATION_HOME);
  return params.toString();
}

export function getLibraryAgentHref(
  libraryAgentId: string,
  organizationId: string | null,
  teamId: string | null,
  activeItem?: string | null,
  activeTab?: string | null,
): string {
  const params = new URLSearchParams();
  params.set("organizationId", organizationId ?? PERSONAL_ORGANIZATION);
  params.set("teamId", teamId ?? ORGANIZATION_HOME);
  if (activeTab) params.set("activeTab", activeTab);
  if (activeItem) params.set("activeItem", activeItem);
  return `/library/agents/${encodeURIComponent(libraryAgentId)}?${params.toString()}`;
}

export function getCopilotStartHref(
  organizationId: string | null,
  teamId: string | null,
  prompt?: string,
) {
  const params = new URLSearchParams();
  params.set("organizationId", organizationId ?? PERSONAL_ORGANIZATION);
  params.set("teamId", teamId ?? ORGANIZATION_HOME);
  if (prompt) params.set("autosubmit", "true");
  return `/copilot?${params.toString()}${prompt ? `#prompt=${encodeURIComponent(prompt)}` : ""}`;
}

export function getCopilotExpertHref(
  expertId: string,
  organizationId: string | null,
  teamId: string | null,
  kickoff = false,
) {
  const params = new URLSearchParams({ expertId });
  params.set("organizationId", organizationId ?? PERSONAL_ORGANIZATION);
  params.set("teamId", teamId ?? ORGANIZATION_HOME);
  if (kickoff) params.set("kickoff", "1");
  return `/copilot?${params.toString()}`;
}
