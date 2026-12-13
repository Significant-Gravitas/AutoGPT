import type { TransactionHistoryView } from "@/app/api/__generated__/models/transactionHistoryView";
import { Button } from "@/components/atoms/Button/Button";
import { useId, type MouseEvent } from "react";
import { Text } from "@/components/atoms/Text/Text";
import type { Transaction } from "../helpers";
import { useReceiptSelection } from "../useReceiptSelection";
import { TransactionRow } from "./TransactionRow";

type Props = {
  transactions: Transaction[];
  view: TransactionHistoryView;
  hasMore: boolean;
  isLoadingMore: boolean;
  isLoadMoreError: boolean;
  onLoadMore: () => Promise<unknown>;
};

export function TransactionHistoryTable({
  transactions,
  view,
  hasMore,
  isLoadingMore,
  isLoadMoreError,
  onLoadMore,
}: Props) {
  const { selectedID, toggleReceipt, selectRelated } =
    useReceiptSelection(transactions);
  const loadMoreID = useId();
  const endID = useId();

  async function loadOlder(event: MouseEvent<HTMLButtonElement>) {
    const restoreFocus = document.activeElement === event.currentTarget;
    await onLoadMore();
    if (restoreFocus)
      requestAnimationFrame(() => {
        const target =
          document.getElementById(loadMoreID) || document.getElementById(endID);
        target?.focus({ preventScroll: true });
      });
  }
  return (
    <div className="overflow-hidden rounded-large border border-border-base bg-surface shadow-subtle">
      <table
        className="w-full table-fixed border-collapse text-left"
        aria-label="Automation credit transactions"
      >
        <colgroup>
          <col />
          <col className="w-0 sm:w-32" />
          <col className="w-24" />
          <col className="w-12 sm:w-24" />
        </colgroup>
        <thead className="border-b border-border-base bg-surface-muted">
          <tr>
            <th scope="col" className="py-3 pr-2 pl-3 sm:pl-5">
              <Text variant="small" weight="medium" as="span" tone="secondary">
                Activity
              </Text>
            </th>
            <th scope="col" className="p-0 sm:px-2 sm:py-3">
              <Text
                variant="small"
                weight="medium"
                as="span"
                tone="secondary"
                className="sr-only sm:not-sr-only"
              >
                Last activity
              </Text>
            </th>
            <th scope="col" className="px-2 py-3 text-right">
              <Text variant="small" weight="medium" as="span" tone="secondary">
                Amount
              </Text>
            </th>
            <th scope="col">
              <span className="sr-only">Details</span>
            </th>
          </tr>
        </thead>
        <tbody>
          {transactions.map((transaction) => (
            <TransactionRow
              key={transaction.id}
              transaction={transaction}
              view={view}
              open={selectedID === transaction.id}
              onToggle={toggleReceipt}
              loadedTransactions={transactions}
              onSelectRelated={selectRelated}
            />
          ))}
        </tbody>
      </table>
      <div className="flex flex-wrap items-center justify-between gap-3 px-3 py-3 sm:px-5">
        <Text variant="small" tone="secondary">
          Latest charges and credits first
        </Text>
        {hasMore ? (
          <Button
            id={loadMoreID}
            variant="secondary"
            size="small"
            className="min-h-11 min-w-0"
            loading={isLoadingMore}
            onClick={(event) => void loadOlder(event)}
          >
            {isLoadMoreError ? "Retry loading more" : "Load more"}
          </Button>
        ) : (
          <Text
            variant="small"
            id={endID}
            tabIndex={-1}
            tone="secondary"
            // oxlint-disable-next-line design-system/no-restyle -- a programmatic focus target that shows no outline
            className="focus:outline-none"
          >
            End of history
          </Text>
        )}
        {isLoadMoreError && (
          <Text
            variant="small"
            role="alert"
            tone="secondary"
            className="w-full"
          >
            We couldn’t load older transactions. Your loaded history is still
            available.
          </Text>
        )}
      </div>
      <Text variant="small" className="sr-only" role="status">
        {isLoadingMore
          ? "Loading older transactions"
          : `${transactions.length} transactions loaded`}
      </Text>
    </div>
  );
}
