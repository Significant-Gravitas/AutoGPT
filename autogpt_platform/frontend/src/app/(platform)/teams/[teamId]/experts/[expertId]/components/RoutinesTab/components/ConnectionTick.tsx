import type { TeamExpertConnection } from "@/app/api/__generated__/models/teamExpertConnection";
import { IntegrationIcons } from "@/app/(platform)/experts/components/ExpertTeamCard/components/IntegrationIcons";
import { Checkbox } from "@/components/atoms/Checkbox/Checkbox";
import { Text } from "@/components/atoms/Text/Text";

import { listServices, nameService } from "../services";

interface Props {
  connection: TeamExpertConnection;
  expertName: string;
  isTicked: boolean;
  onChange: () => void;
}

export function ConnectionTick({
  connection,
  expertName,
  isTicked,
  onChange,
}: Props) {
  const service = nameService(connection);
  return (
    <li>
      <label className="flex cursor-pointer items-center gap-3 py-2.5">
        <Checkbox
          checked={isTicked}
          onCheckedChange={onChange}
          aria-label={[service, connection.title].filter(Boolean).join(", ")}
        />
        <IntegrationIcons
          expertName={expertName}
          providers={listServices([connection])}
          isTeams
        />
        <Text as="span" variant="body" weight="medium" tone="primary">
          {service}
        </Text>
        <Text
          as="span"
          variant="small"
          tone="secondary"
          className="min-w-0 truncate"
        >
          {connection.title}
        </Text>
      </label>
    </li>
  );
}
