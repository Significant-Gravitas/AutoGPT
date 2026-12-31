"use client";

import type { OrgAccessStatus } from "@/app/api/__generated__/models/orgAccessStatus";
import { Badge } from "@/components/atoms/Badge/Badge";
import { Button } from "@/components/atoms/Button/Button";
import { Link } from "@/components/atoms/Link/Link";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { TurnAccountOffDialog } from "../../../organizations/components/TurnAccountOffDialog/TurnAccountOffDialog";
import { TurnOnDialog } from "../../../organizations/components/TurnOnDialog/TurnOnDialog";
import { getTeamCustomersHref } from "../../../organizations/helpers";
import { formatDate } from "../../helpers";
import { useOrgAccessControl } from "./useOrgAccessControl";

interface Props {
  userId: string;
}

export function OrgAccessControl({ userId }: Props) {
  const { status, isLoading, retry, question, ask, close, setUp } =
    useOrgAccessControl(userId);

  if (isLoading) return <Skeleton className="h-10 w-full rounded-lg" />;
  if (!status) {
    return (
      <div className="flex items-center justify-between gap-4">
        <Text variant="small" tone="muted">
          Couldn&apos;t load organization access.
        </Text>
        <Button variant="secondary" size="small" onClick={retry}>
          Retry
        </Button>
      </div>
    );
  }

  return (
    <div
      className="flex items-center justify-between gap-3"
      data-testid="org-access-control"
    >
      <div className="flex min-w-0 flex-col gap-0.5">
        <div className="flex items-center gap-2">
          <Text variant="body" weight="medium" as="span">
            Organization features
          </Text>
          <Badge variant={status.has_access ? "success" : "info"} size="small">
            {status.has_access ? "On" : "Off"}
          </Badge>
        </div>
        <Text variant="small" tone="muted">
          {describeAccess(status)}
        </Text>
        <Link
          href={getTeamCustomersHref(status.email)}
          variant="secondary"
          className="w-fit"
        >
          Open in Team customers
        </Link>
      </div>
      <Button
        variant="secondary"
        size="small"
        onClick={() => ask(status.grant ? "turn-off" : "turn-on")}
      >
        {status.grant ? "Turn off" : "Turn on"}
      </Button>
      {question === "turn-on" ? (
        <TurnOnDialog
          initialEmail={status.email}
          onSetUp={setUp}
          onClose={close}
        />
      ) : null}
      {question === "turn-off" ? (
        <TurnAccountOffDialog
          userID={userId}
          email={status.email}
          onClose={close}
        />
      ) : null}
    </div>
  );
}

function describeAccess(status: OrgAccessStatus) {
  if (status.grant) {
    const by = status.grant.granted_by_email
      ? ` by ${status.grant.granted_by_email}`
      : "";
    return `Turned on ${formatDate(status.grant.granted_at)}${by}.`;
  }
  const [inherited] = status.inherited_from;
  if (inherited) {
    return inherited.via === "invitation"
      ? `Invited to ${inherited.org_name}, which has organizations.`
      : `Member of ${inherited.org_name}, which has organizations.`;
  }
  return "Organizations are hidden for this account.";
}
