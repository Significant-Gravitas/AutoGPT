import { ArrowDown01Icon } from "@hugeicons/core-free-icons";

import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";

import { CHARGES_ID, type ManagedTeam } from "../../helpers";
import { chargesHeading, noCharges } from "./charge-words";
import { ChargeRow } from "./ChargeRow";
import { useChargesCard } from "./useChargesCard";

interface Props {
  scrollsIntoView: boolean;
  // On the side of the teams somebody manages: those teams' charges alone.
  teams?: ManagedTeam[];
  // On their own side: their own charges alone, in any team.
  isYours?: boolean;
}

// The charges the viewer's role covers, as the server answers them.
export function ChargesCard({ scrollsIntoView, teams, isYours }: Props) {
  const {
    cardRef,
    charges,
    loadedCharges,
    view,
    isLoading,
    isError,
    isRefreshError,
    retry,
    canShowMore,
    isLoadingMore,
    isLoadMoreError,
    showMore,
    selectedID,
    toggleReceipt,
    openRelated,
  } = useChargesCard({ scrollsIntoView, teams, isYours });

  if (isLoading) return <Skeleton className="h-96 w-full rounded-2xl" />;
  if (isError) return <ErrorCard context="the charges" onRetry={retry} />;

  const onlyTeam = teams?.length === 1 ? teams[0].name : null;
  const heading = chargesHeading(view, onlyTeam);
  const isNarrowed = teams !== undefined || isYours === true;
  const nothing = noCharges(view, isNarrowed && canShowMore);
  return (
    <section
      ref={cardRef}
      id={CHARGES_ID}
      tabIndex={-1}
      aria-label={heading}
      className="flex scroll-mt-4 flex-col rounded-2xl border border-border-base bg-surface px-5 pt-4 pb-1 focus:outline-none sm:px-6"
    >
      <div className="flex items-baseline justify-between gap-3 border-b border-separator pb-3">
        <Text variant="body" weight="medium" as="h2">
          {heading}
        </Text>
        <Text variant="small" tone="muted">
          Newest first
        </Text>
      </div>
      {charges.length === 0 ? (
        <div className="flex flex-col gap-1 py-4">
          <Text variant="body">{nothing.title}</Text>
          <Text variant="small" tone="secondary">
            {nothing.detail}
          </Text>
        </div>
      ) : (
        <>
          {view === "billing" ? (
            <div className="border-b border-separator py-3">
              <Text variant="small" tone="secondary">
                What a charge was for is shown only to the person who ran it,
                their team&apos;s admins, and the owner and admins.
              </Text>
            </div>
          ) : null}
          <ul className="flex flex-col divide-y divide-separator">
            {charges.map((charge) => (
              <ChargeRow
                key={charge.id}
                charge={charge}
                view={view}
                isOneTeam={onlyTeam !== null}
                isOpen={selectedID === charge.id}
                onToggle={() => toggleReceipt(charge.id)}
                loadedCharges={loadedCharges}
                onSelectRelated={openRelated}
              />
            ))}
          </ul>
        </>
      )}
      {isRefreshError ? (
        <div
          role="alert"
          className="flex flex-wrap items-center justify-between gap-2 border-t border-separator py-2"
        >
          <Text variant="small" tone="secondary">
            History couldn&apos;t be refreshed. Showing previously loaded
            activity.
          </Text>
          <Button variant="ghost" size="small" onClick={retry}>
            Try again
          </Button>
        </div>
      ) : null}
      {canShowMore ? (
        <div className="flex flex-wrap items-center gap-3 border-t border-separator py-2">
          <Button
            variant="ghost"
            size="small"
            loading={isLoadingMore}
            onClick={showMore}
            rightIcon={<Icon icon={ArrowDown01Icon} size={16} />}
          >
            Show more
          </Button>
          {isLoadMoreError ? (
            <Text variant="small" tone="secondary" role="alert">
              We couldn&apos;t load older transactions.
            </Text>
          ) : null}
        </div>
      ) : null}
    </section>
  );
}
