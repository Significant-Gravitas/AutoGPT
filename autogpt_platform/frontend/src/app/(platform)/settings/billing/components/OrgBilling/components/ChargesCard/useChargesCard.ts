import { useEffect, useRef, useState } from "react";

import { useReceiptSelection } from "../../../AutomationCreditsTab/TransactionHistoryCard/useReceiptSelection";
import { useTransactionHistoryCard } from "../../../AutomationCreditsTab/TransactionHistoryCard/useTransactionHistoryCard";

import type { ManagedTeam } from "../../helpers";
import type { Transaction } from "../../../AutomationCreditsTab/TransactionHistoryCard/helpers";

const FIRST_SHOWN = 5;

interface Args {
  scrollsIntoView: boolean;
  teams?: ManagedTeam[];
  isYours?: boolean;
}

export function useChargesCard({
  scrollsIntoView,
  teams,
  isYours = false,
}: Args) {
  const history = useTransactionHistoryCard();
  const charges = history.transactions.filter(
    (charge) =>
      (!isYours || charge.initiated_by_you) &&
      (!teams || isInTeams(charge, teams)),
  );
  const [isExpanded, setIsExpanded] = useState(false);
  const shown = isExpanded ? charges : charges.slice(0, FIRST_SHOWN);
  const { selectRelated, ...receipts } = useReceiptSelection(charges);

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

  // The retry button leaves with the error, and would take the focus along.
  const isRetryingRef = useRef(false);
  const hasFailed = history.isError || history.isRefreshError;
  useEffect(
    function focusChargesAfterRetry() {
      const card = cardRef.current;
      if (!isRetryingRef.current || !card || hasFailed) return;
      isRetryingRef.current = false;
      card.focus({ preventScroll: true });
    },
    [history.isLoading, hasFailed],
  );

  async function retry() {
    isRetryingRef.current = true;
    const { isError } = await history.refetch();
    if (isError) isRetryingRef.current = false;
  }

  function showMore() {
    if (!isExpanded && charges.length > FIRST_SHOWN) setIsExpanded(true);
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
    loadedCharges: charges,
    view: isYours ? ("own" as const) : history.view,
    isLoading: history.isLoading,
    isError: history.isError,
    isRefreshError: history.isRefreshError,
    retry: () => void retry(),
    canShowMore: history.hasMore || shown.length < charges.length,
    isLoadingMore: history.isLoadingMore,
    isLoadMoreError: history.isLoadMoreError,
    showMore,
    openRelated,
    ...receipts,
  };
}

// Someone who manages teams is also sent their own work elsewhere. All that
// others did is in a team they manage.
function isInTeams(charge: Transaction, teams: ManagedTeam[]) {
  if (!charge.initiated_by_you) return true;
  return teams.some((team) => team.id === charge.team_id);
}
