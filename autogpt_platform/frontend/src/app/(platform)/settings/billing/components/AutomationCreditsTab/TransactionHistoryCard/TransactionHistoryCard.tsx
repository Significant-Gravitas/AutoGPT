"use client";

import { motion, useReducedMotion } from "framer-motion";
import { useId } from "react";
import { Button } from "@/components/atoms/Button/Button";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";
import { getSectionMotionProps } from "../../../helpers";
import type { TransactionHistoryView } from "@/app/api/__generated__/models/transactionHistoryView";
import { TransactionHistoryTable } from "./components/TransactionHistoryTable";
import {
  emptyHistory,
  historyDescription,
  historyHeading,
} from "./history-view";
import { useTransactionHistoryCard } from "./useTransactionHistoryCard";

type Props = { index?: number };

export function TransactionHistoryCard({ index = 0 }: Props) {
  const reduceMotion = useReducedMotion();
  const history = useTransactionHistoryCard();
  const headingID = useId();

  async function retryHistory() {
    await history.refetch();
    document.getElementById(headingID)?.focus({ preventScroll: true });
  }
  return (
    <motion.section
      {...getSectionMotionProps(index, Boolean(reduceMotion))}
      className="flex w-full flex-col gap-3"
      aria-label="Transaction history"
    >
      <div className="flex flex-wrap items-end justify-between gap-2 px-4">
        <div>
          <Text
            variant="body"
            weight="medium"
            as="h2"
            id={headingID}
            tabIndex={-1}
            // oxlint-disable-next-line design-system/no-restyle -- a programmatic focus target that shows no outline
            className="focus:outline-none"
          >
            {historyHeading(history.view)}
          </Text>
          <Text variant="small" tone="secondary" className="mt-1">
            {historyDescription(history.view)}
          </Text>
        </div>
        <Text variant="small" tone="secondary">
          USD · Your local time
        </Text>
      </div>
      {history.isLoading ? (
        <HistorySkeleton />
      ) : history.isError ? (
        <ErrorCard
          context="transaction history"
          hint="We couldn’t load your transactions. Please try again."
          onRetry={() => void retryHistory()}
        />
      ) : history.transactions.length === 0 ? (
        <EmptyHistory view={history.view} />
      ) : (
        <TransactionHistoryTable
          transactions={history.transactions}
          view={history.view}
          hasMore={history.hasMore}
          isLoadingMore={history.isLoadingMore}
          isLoadMoreError={history.isLoadMoreError}
          onLoadMore={() => history.loadMore()}
        />
      )}
      {history.isRefreshError && (
        <div
          className="flex flex-wrap items-center justify-between gap-2 px-4"
          role="alert"
        >
          <Text variant="small" tone="secondary">
            History couldn’t be refreshed. Showing previously loaded activity.
          </Text>
          <Button
            variant="ghost"
            size="small"
            onClick={() => void retryHistory()}
          >
            Try again
          </Button>
        </div>
      )}
      <Text variant="small" tone="secondary" className="mx-4">
        Each workflow run combines its recorded charges and adjustments. Only
        runs with credit activity appear here.
      </Text>
    </motion.section>
  );
}

function HistorySkeleton() {
  return (
    <div
      role="status"
      aria-label="Loading transaction history"
      className="rounded-large border border-border-base bg-surface p-5"
    >
      <div className="space-y-6">
        {Array.from({ length: 5 }, (_, index) => (
          <div key={index} className="flex items-center justify-between gap-6">
            <Skeleton className="h-5 w-40" />
            <Skeleton className="h-5 w-16" />
          </div>
        ))}
      </div>
    </div>
  );
}

function EmptyHistory({ view }: { view: TransactionHistoryView }) {
  const copy = emptyHistory(view);
  return (
    <div className="rounded-large border border-border-base bg-surface px-5 py-10 text-center">
      <Text variant="body" weight="medium">
        {copy.title}
      </Text>
      <Text variant="small" tone="secondary" className="mt-2">
        {copy.detail}
      </Text>
    </div>
  );
}
