import type { TeamExpertConnection } from "@/app/api/__generated__/models/teamExpertConnection";
import { serviceLabelFromIcon } from "@/components/contextual/IntegrationsPanel/helpers";

function iconOf({ service_icon, provider }: TeamExpertConnection) {
  return service_icon ?? provider;
}

/** Each service once, by its logo. */
export function listServices(connections: TeamExpertConnection[]) {
  return [...new Set(connections.map(iconOf))];
}

export function nameService(connection: TeamExpertConnection) {
  return connection.service_name ?? serviceLabelFromIcon(iconOf(connection));
}

/** Of one that was ticked, and that somebody took from the expert since. */
export function sayRemoved(connection: TeamExpertConnection) {
  const title = connection.title ? ` (${connection.title})` : "";
  return `${nameService(connection)}${title} was removed meanwhile, so it isn't ticked any more.`;
}
