import { ArrowRight01Icon } from "@hugeicons/core-free-icons";
import Link from "next/link";

import { useGetV1ListSharedCredentials } from "@/app/api/__generated__/endpoints/integrations/integrations";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { okData } from "@/app/api/helpers";
import { Icon } from "@/components/atoms/Icon/Icon";
import { serviceName } from "@/components/contextual/IntegrationsPanel/helpers";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { TeamRow } from "@/components/molecules/TeamRow/TeamRow";

import { toRow } from "../ConnectServiceDialog/owner/OwnerChoices";

interface Props {
  orgID: string;
  team: TeamResponse;
}

/** What one of the person's teams has connected; opens the team's page. */
export function TeamConnectionsRow({ orgID, team }: Props) {
  const { data, isError } = useGetV1ListSharedCredentials(
    { team_id: team.id },
    {
      request: getTenantRequestInit(orgID, null),
      query: { select: okData },
    },
  );
  const services = new Set(
    data?.filter(({ team_id }) => team_id === team.id).map(serviceName),
  );
  const detail = data
    ? [...services].sort().join(", ") || "Nothing connected yet"
    : isError
      ? `Couldn't load ${team.name}'s connections.`
      : "Loading…";

  return (
    <li>
      <Link
        href={`/teams/${team.id}?tab=experts`}
        className="flex items-center gap-3 p-3 transition-colors hover:bg-surface-hover focus-visible:ring-2 focus-visible:ring-focus focus-visible:outline-none focus-visible:ring-inset"
      >
        <TeamRow team={toRow(team)} detail={detail} />
        <Icon icon={ArrowRight01Icon} size={16} tone="muted" />
      </Link>
    </li>
  );
}
