import { useId } from "react";

import type { TransactionHistoryView } from "@/app/api/__generated__/models/transactionHistoryView";
import { Text } from "@/components/atoms/Text/Text";
import { useNowMinute } from "@/hooks/useNowMinute";

import { TransactionReceipt } from "../../../AutomationCreditsTab/TransactionHistoryCard/components/TransactionReceipt";
import {
  formatActivityDate,
  type Transaction,
} from "../../../AutomationCreditsTab/TransactionHistoryCard/helpers";
import {
  chargeAmount,
  chargedTo,
  chargeName,
  chargeTime,
  UNNAMED_WORKFLOW,
} from "./charge-words";

interface Props {
  charge: Transaction;
  view: TransactionHistoryView;
  isOneTeam: boolean;
  isOpen: boolean;
  onToggle: () => void;
  loadedCharges: Transaction[];
  onSelectRelated: (executionID: string) => void;
}

// A charge, which opens its receipt.
export function ChargeRow({
  charge,
  view,
  isOneTeam,
  isOpen,
  onToggle,
  loadedCharges,
  onSelectRelated,
}: Props) {
  const receiptID = useId();
  const now = new Date(useNowMinute());
  const time = chargeTime(charge.transaction_time, now);
  const whose = chargedTo(charge, view, isOneTeam);
  const fullTime = formatActivityDate(charge.transaction_time).full;

  return (
    <li>
      <button
        type="button"
        id={`transaction-details-${charge.id}`}
        aria-expanded={isOpen}
        aria-controls={isOpen ? receiptID : undefined}
        onClick={onToggle}
        className="-mx-2 flex w-[calc(100%+1rem)] items-center gap-3 rounded-lg px-2 py-3 text-left transition-colors hover:bg-surface-muted focus-visible:ring-2 focus-visible:ring-focus focus-visible:outline-none"
      >
        <span className="flex min-w-0 flex-1 flex-col">
          <Text variant="body" weight="medium" as="span" className="truncate">
            {chargeName(charge)}
          </Text>
          <Text variant="small" tone="muted" as="span" className="flex">
            <span data-testid="charged-to" className="truncate">
              {whose}
            </span>
            <span className="shrink-0 whitespace-pre md:hidden">
              {whose ? ` · ${time}` : time}
            </span>
          </Text>
        </span>
        <Text
          variant="small"
          tone="muted"
          as="span"
          title={fullTime}
          className="w-40 shrink-0 max-md:hidden"
        >
          {time}
        </Text>
        <Text
          variant="body"
          as="span"
          tabular
          className="shrink-0 text-right whitespace-nowrap md:w-20"
        >
          {chargeAmount(charge.amount)}
        </Text>
      </button>
      {isOpen ? (
        <TransactionReceipt
          transaction={charge}
          receiptID={receiptID}
          loadedTransactions={loadedCharges}
          onSelectRelated={onSelectRelated}
          name={chargeName(charge)}
          unnamedWorkflow={UNNAMED_WORKFLOW}
        />
      ) : null}
    </li>
  );
}
