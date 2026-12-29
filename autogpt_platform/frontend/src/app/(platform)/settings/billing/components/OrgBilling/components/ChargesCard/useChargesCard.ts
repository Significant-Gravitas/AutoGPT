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
  const { selectRelated, ...receipts } = useReceiptSelection(
    history.transactions,
  );

  const cardRef = useRef<HTMLElement>(null);
  const hasScrolledRef = useRef(false);
  useEffect(
    function scrollToCharges() {
      const card = cardRef.current;
      if (!scrollsIntoView || !card || hasScrolledRef.current) return;
      hasScrolledRef.current = true;
      card.scrollIntoView({ block: "start" });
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

  // The related charge may be past the first few.
  function openRelated(executionID: string) {
    setIsExpanded(true);
    selectRelated(executionID);
  }

  return {
    cardRef,
    charges: shown,
    loadedCharges: history.transactions,
    view: history.view,
    isLoading: history.isLoading,
    isError: history.isError,
    isRefreshError: history.isRefreshError,
    retry: () => void history.refetch(),
    canShowMore: history.hasMore || shown.length < history.transactions.length,
    isLoadingMore: history.isLoadingMore,
    isLoadMoreError: history.isLoadMoreError,
    showMore,
    openRelated,
    ...receipts,
  };
}
