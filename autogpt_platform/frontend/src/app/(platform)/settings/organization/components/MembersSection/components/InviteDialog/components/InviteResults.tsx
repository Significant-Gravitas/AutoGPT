import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";

import { canTakeInvitations } from "../../../plan";
import { NotEmailed } from "../../NotEmailed";
import { ShareLinkButton } from "../../ShareLinkButton";
import { onlyNotEmailed, type Result } from "../results";
import { ResultRow } from "./ResultRow";

interface Props {
  results: Result[];
  orgName: string;
  plan: OrgPlanResponse | undefined;
  retrying: string | null;
  onRetry: (email: string) => void;
  onInviteMore: () => void;
  onDone: () => void;
}

export function InviteResults({
  results,
  orgName,
  plan,
  retrying,
  onRetry,
  onInviteMore,
  onDone,
}: Props) {
  const notEmailed = onlyNotEmailed(results);
  const missingSeats = results.filter(
    ({ outcome }) => outcome.kind === "no-seat",
  ).length;
  const hasLinks = results.some(({ outcome }) => outcome.kind === "sent");

  if (notEmailed)
    return (
      <div className="flex flex-col gap-4">
        <NotEmailed sent={notEmailed} plan={plan} />
        <div className="flex flex-col-reverse gap-2 pt-2 lg:flex-row lg:justify-end">
          <Button variant="secondary" onClick={onDone}>
            Done
          </Button>
          <ShareLinkButton
            sent={notEmailed}
            orgName={orgName}
            variant="primary"
          />
        </div>
      </div>
    );

  return (
    <div className="flex flex-col gap-4">
      <ul className="flex flex-col divide-y divide-separator">
        {results.map((result) => (
          <ResultRow
            key={result.email}
            result={result}
            orgName={orgName}
            missingSeats={missingSeats}
            isRetrying={retrying === result.email}
            canRetry={retrying === null}
            onRetry={() => onRetry(result.email)}
          />
        ))}
      </ul>
      {hasLinks ? (
        <Text variant="small" tone="muted">
          A link is shown only here. Later, sending an invitation again makes a
          new link and the old one stops working.
        </Text>
      ) : null}
      <div className="flex flex-col gap-2 pt-2 lg:flex-row-reverse">
        <Button disabled={retrying !== null} onClick={onDone}>
          Done
        </Button>
        {canTakeInvitations(plan) ? (
          <Button
            variant="secondary"
            disabled={retrying !== null}
            onClick={onInviteMore}
          >
            Invite more people
          </Button>
        ) : null}
      </div>
    </div>
  );
}
