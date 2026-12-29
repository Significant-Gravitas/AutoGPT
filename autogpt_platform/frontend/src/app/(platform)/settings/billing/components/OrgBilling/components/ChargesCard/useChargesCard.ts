import { useEffect, useRef, useState } from "react";

import { useReceiptSelection } from "../../../AutomationCreditsTab/TransactionHistoryCard/useReceiptSelection";
import { useTransactionHistoryCard } from "../../../AutomationCreditsTab/TransactionHistoryCard/useTransactionHistoryCard";

const FIRST_SHOWN = 5;

interface Args {
  scrollsIntoView: boolean;
}

export function useChargesCard({ scrollsIntoView }: Args) {
  const history = useTransactionHistoryCard();
  const [isExpanded, setIsExpanded] = useState(false);
  const shown = isExpanded
    ? history.transactions
    : history.transactions.slice(0, FIRST_SHOWN);
  const receipts = useReceiptSelection(shown);

  const cardRef = useRef<HTMLElement>(null);
  const hasScrolledRef = useRef(false);
  useEffect(
    function scrollToCharges() {
      if (!scrollsIntoView || history.isLoading || hasScrolledRef.current)
        return;
      hasScrolledRef.current = true;
      cardRef.current?.scrollIntoView({ block: "start" });
    },
    [scrollsIntoView, history.isLoading],
  );

  function showMore() {
    if (!isExpanded && history.transactions.length > FIRST_SHOWN)
      setIsExpanded(true);
    else {
      setIsExpanded(true);
      void history.loadMore();
    }
  }

  return {
    cardRef,
    charges: shown,
    view: history.view,
    isLoading: history.isLoading,
    isError: history.isError,
    retry: () => void history.refetch(),
    canShowMore: history.hasMore || shown.length < history.transactions.length,
    isLoadingMore: history.isLoadingMore,
    isLoadMoreError: history.isLoadMoreError,
    showMore,
    ...receipts,
  };
}
