import { Button } from "@/components/atoms/Button/Button";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { useNowMinute } from "@/hooks/useNowMinute";

import type { SpendDays } from "../../../../../spend-days";
import { useTransactionHistoryCard } from "../../../../AutomationCreditsTab/TransactionHistoryCard/useTransactionHistoryCard";
import {
  chargeAmount,
  chargedTo,
  chargeName,
  chargeTime,
} from "../../ChargesCard/charge-words";
import type { ManagedTeam } from "../../../helpers";
import {
  historyPart,
  isInTeams,
  shownInRows,
  type ChargesScope,
} from "../../ChargesCard/charges-scope";

const SHOWN = 4;

interface Props {
  scope: ChargesScope;
  days: SpendDays;
  // Someone who manages several teams: those teams' charges alone.
  teams?: ManagedTeam[];
}

// The newest charges of the team or the person a panel shows.
export function PanelCharges({ scope, days, teams }: Props) {
  const now = new Date(useNowMinute());
  const history = useTransactionHistoryCard(historyPart(scope, days));
  const charges = history.transactions
    .filter((charge) => !teams || isInTeams(charge, teams))
    .slice(0, SHOWN);
  if (!history.isLoading && !history.isError && charges.length === 0)
    return null;

  return (
    <section aria-label="Latest charges" className="mt-5 flex flex-col">
      <Text variant="small" tone="muted" as="h3">
        Latest charges
      </Text>
      {history.isLoading ? (
        <Skeleton className="mt-2 h-40 w-full" />
      ) : history.isError ? (
        <div className="flex flex-col items-start gap-0.5 pt-2">
          <Text variant="body">Couldn&apos;t load</Text>
          <Button
            variant="link"
            size="inline-xs"
            onClick={() => void history.refetch()}
          >
            Try again
          </Button>
        </div>
      ) : (
        <>
          <ul className="flex flex-col divide-y divide-separator">
            {charges.map((charge) => (
              <li key={charge.id} className="flex items-center gap-3 py-2.5">
                <span className="flex min-w-0 flex-1 flex-col">
                  <Text
                    variant="body"
                    weight="medium"
                    as="span"
                    className="truncate"
                  >
                    {chargeName(charge)}
                  </Text>
                  <Text
                    variant="small"
                    tone="muted"
                    as="span"
                    className="truncate"
                  >
                    {[
                      chargedTo(charge, shownInRows(scope)),
                      chargeTime(charge.transaction_time, now),
                    ]
                      .filter(Boolean)
                      .join(" · ")}
                  </Text>
                </span>
                <Text variant="body" as="span" tabular className="shrink-0">
                  {chargeAmount(charge.amount)}
                </Text>
              </li>
            ))}
          </ul>
          {history.view === "billing" && !scope.person?.isYou ? (
            <Text variant="small" tone="secondary" className="mt-1">
              {detailsShownTo(scope)}
            </Text>
          ) : null}
        </>
      )}
    </section>
  );
}

function detailsShownTo({ team }: ChargesScope) {
  const admins = team
    ? team.id
      ? `${team.name}'s team admins, `
      : ""
    : "their team's admins, ";
  return `Which workflow it was is shown to the person who ran it, ${admins}the owner and admins.`;
}
