import { WorkflowSquare01Icon } from "@hugeicons/core-free-icons";
import type { ReactNode } from "react";

import { OverviewCard } from "@/app/(platform)/experts/[expertId]/components/ExpertOverview/components/OverviewCard";
import type { SharedCredentialMeta } from "@/app/api/__generated__/models/sharedCredentialMeta";
import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import {
  serviceIcon,
  serviceName,
} from "@/components/contextual/IntegrationsPanel/helpers";
import { IntegrationLogo } from "@/components/molecules/IntegrationLogo/IntegrationLogo";
import { nameFirstInSentence } from "@/components/molecules/TeamRow/helpers";

import { describeAllNeeds } from "../../needs";
import type { TeamExpertTab } from "../../useTeamExpertTab";
import { useWorksWith } from "../../useWorksWith";

const MOST_SHOWN = 4;

interface Props {
  expert: TeamExpert;
  orgName: string;
  teamName: string;
  onOpenTab: (tab: TeamExpertTab) => void;
}

/** Its workflows, and the connections it may use: each opens on its tab. */
export function WorksWith({ expert, orgName, teamName, onOpenTab }: Props) {
  const { used, isError, retry, needsOf } = useWorksWith(expert);
  const { workflows } = expert;
  const openConnections = () => onOpenTab("connections");

  function nameConnection(connection: SharedCredentialMeta) {
    const name = serviceName(connection);
    const isAmongSeveral =
      used !== null &&
      used.filter((other) => serviceName(other) === name).length > 1;
    const account = connection.username || connection.title;
    return isAmongSeveral && account ? `${name} (${account})` : name;
  }

  return (
    <OverviewCard title={`What ${expert.name} works with`}>
      <ul className="divide-y divide-separator">
        <Row
          sign={<Icon icon={WorkflowSquare01Icon} size={18} tone="muted" />}
          name={describeCount(workflows.length)}
          detail={used ? describeAllNeeds(workflows.map(needsOf)) : null}
          onOpen={() => onOpenTab("workflows")}
        />
        {used?.slice(0, MOST_SHOWN).map((connection) => (
          <Row
            key={connection.id}
            sign={
              <IntegrationLogo provider={serviceIcon(connection)} size={18} />
            }
            name={nameConnection(connection)}
            detail={`${connection.team_id ? nameFirstInSentence(teamName) : orgName}'s`}
            onOpen={openConnections}
          />
        ))}
        {used && used.length > MOST_SHOWN ? (
          <Row
            name={`and ${used.length - MOST_SHOWN} more`}
            onOpen={openConnections}
          />
        ) : null}
        {used?.length === 0 ? (
          <Row name="No connections yet" onOpen={openConnections} />
        ) : null}
      </ul>
      {used ? null : isError ? (
        <div role="alert" className="flex flex-wrap items-center gap-2">
          <Text variant="small" tone="muted">
            Couldn&apos;t load {expert.name}&apos;s connections.
          </Text>
          <Button variant="link" size="inline" onClick={retry}>
            Try again
          </Button>
        </div>
      ) : (
        <Skeleton className="h-16 w-full rounded-lg" />
      )}
    </OverviewCard>
  );
}

function describeCount(workflows: number) {
  if (workflows === 0) return "No workflows yet";
  return workflows === 1 ? "1 workflow" : `${workflows} workflows`;
}

interface RowProps {
  sign?: ReactNode;
  name: string;
  detail?: string | null;
  onOpen: () => void;
}

function Row({ sign, name, detail, onOpen }: RowProps) {
  return (
    <li>
      <button
        type="button"
        onClick={onOpen}
        className="flex w-full items-center gap-3 rounded-md py-2.5 text-left outline-none focus-visible:ring-2 focus-visible:ring-focus"
      >
        {sign ? (
          <span aria-hidden className="flex size-5 shrink-0 items-center">
            {sign}
          </span>
        ) : null}
        <Text
          as="span"
          variant="body"
          tone={sign ? "primary" : "secondary"}
          className="min-w-0 flex-1 truncate"
        >
          {name}
        </Text>
        {detail ? (
          <Text as="span" variant="small" tone="muted" className="shrink-0">
            {detail}
          </Text>
        ) : null}
      </button>
    </li>
  );
}
