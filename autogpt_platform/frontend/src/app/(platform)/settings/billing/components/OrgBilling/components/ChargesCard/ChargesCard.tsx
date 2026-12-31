import { ArrowDown01Icon } from "@hugeicons/core-free-icons";
import { useRef, type RefObject } from "react";

import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";

import type { SpendDays } from "../../../../spend-days";
import { CHARGES_ID, type ManagedTeam } from "../../helpers";
import { noCharges } from "./charge-words";
import { ChargeRow } from "./ChargeRow";
import { chargesKey, shownInRows, type ChargesScope } from "./charges-scope";
import { useChargesCard } from "./useChargesCard";
import { useFocusKept } from "./useFocusKept";

interface Props {
  heading: string;
  scope?: ChargesScope | null;
  // The days of the card above, or null for the newest of all.
  days: SpendDays | null;
  // Someone who manages several teams: those teams' charges alone.
  teams?: ManagedTeam[];
  // Whether it is known by now which charges to ask for.
  isReady: boolean;
  scrollsIntoView: boolean;
  // Back from a team's or a person's charges to all of them.
  onShowAll?: () => void;
  // To the days before the ones shown. Left out when there are none.
  onShowEarlier?: () => void;
}

// The charges of the days, and of the team or the person, that are picked: as
// many as the viewer's role covers.
export function ChargesCard({
  isReady,
  onShowAll,
  onShowEarlier,
  ...props
}: Props) {
  const keepFocus = useFocusKept();
  const hasScrolledRef = useRef(false);

  function keepingFocus(change: (() => void) | undefined) {
    if (!change) return undefined;
    return () => {
      keepFocus();
      change();
    };
  }

  if (!isReady) return <Skeleton className="h-64 w-full rounded-2xl" />;
  return (
    <ChargesList
      key={chargesKey(props.scope ?? null, props.days)}
      {...props}
      hasScrolledRef={hasScrolledRef}
      onShowAll={keepingFocus(onShowAll)}
      onShowEarlier={keepingFocus(onShowEarlier)}
    />
  );
}

interface ListProps extends Omit<Props, "isReady"> {
  // The page goes to the charges once, not again for each list.
  hasScrolledRef: RefObject<boolean>;
}

function ChargesList({
  heading,
  scope = null,
  days,
  teams,
  scrollsIntoView,
  hasScrolledRef,
  onShowAll,
  onShowEarlier,
}: ListProps) {
  const card = useChargesCard({
    scope,
    days,
    teams,
    scrollsIntoView,
    hasScrolledRef,
  });
  const { charges, view, isLoading } = card;
  const isYours = scope?.person?.isYou ?? false;
  // The viewer's own charges are of no days only where their work never used
  // anything, so there are no older ones to look for.
  const canShowMore =
    card.canShowMore && !(isYours && !days && charges.length === 0);
  const showEarlier =
    days && !isLoading && !canShowMore ? onShowEarlier : undefined;

  if (card.isError)
    return (
      <section
        ref={card.cardRef}
        id={CHARGES_ID}
        tabIndex={-1}
        aria-label={heading}
        className="flex flex-col gap-3 focus:outline-none"
      >
        <ChargesHeader heading={heading} days={days} onShowAll={onShowAll} />
        <ErrorCard context="the charges" onRetry={card.retry} />
      </section>
    );

  const nothing = noCharges({
    view: isYours ? "own" : view,
    days,
    onlyThose: teams ? "in your teams" : isYours ? "yours" : null,
    hasOlder: canShowMore,
  });
  return (
    <section
      ref={card.cardRef}
      id={CHARGES_ID}
      tabIndex={-1}
      aria-label={heading}
      aria-busy={isLoading || undefined}
      className="flex scroll-mt-4 flex-col rounded-2xl border border-border-base bg-surface px-5 pt-4 pb-1 focus:outline-none sm:px-6"
    >
      <div className="border-b border-separator pb-3">
        <ChargesHeader heading={heading} days={days} onShowAll={onShowAll} />
      </div>
      {isLoading ? (
        <Skeleton className="my-4 h-64 w-full" />
      ) : charges.length === 0 ? (
        <div className="flex flex-col gap-1 py-4">
          <div className="flex flex-wrap items-baseline gap-x-2">
            <Text variant="body">{nothing.title}</Text>
            {showEarlier ? <ShowEarlier onClick={showEarlier} /> : null}
          </div>
          {nothing.detail ? (
            <Text variant="small" tone="secondary">
              {nothing.detail}
            </Text>
          ) : null}
        </div>
      ) : (
        <>
          {view === "billing" && !isYours ? (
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
                shows={shownInRows(scope)}
                isOpen={card.selectedID === charge.id}
                onToggle={() => card.toggleReceipt(charge.id)}
                loadedCharges={card.loadedCharges}
                onSelectRelated={card.openRelated}
              />
            ))}
          </ul>
        </>
      )}
      {showEarlier && charges.length > 0 ? (
        <div className="flex flex-wrap items-baseline gap-x-2 border-t border-separator py-3">
          <Text variant="small" tone="secondary">
            {`That's all from ${days?.label}.`}
          </Text>
          <ShowEarlier onClick={showEarlier} />
        </div>
      ) : null}
      {card.isRefreshError ? (
        <div
          role="alert"
          className="flex flex-wrap items-center justify-between gap-2 border-t border-separator py-2"
        >
          <Text variant="small" tone="secondary">
            History couldn&apos;t be refreshed. Showing previously loaded
            activity.
          </Text>
          <Button variant="ghost" size="small" onClick={card.retry}>
            Try again
          </Button>
        </div>
      ) : null}
      {canShowMore ? (
        <div className="flex flex-wrap items-center gap-3 border-t border-separator py-2">
          <Button
            variant="ghost"
            size="small"
            loading={card.isLoadingMore}
            onClick={card.showMore}
            rightIcon={<Icon icon={ArrowDown01Icon} size={16} />}
          >
            Show more
          </Button>
          {card.isLoadMoreError ? (
            <Text variant="small" tone="secondary" role="alert">
              We couldn&apos;t load older transactions.
            </Text>
          ) : null}
        </div>
      ) : null}
    </section>
  );
}

type HeaderProps = Pick<Props, "heading" | "days" | "onShowAll">;

function ChargesHeader({ heading, days, onShowAll }: HeaderProps) {
  return (
    <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1">
      <span className="flex min-w-0 flex-wrap items-baseline gap-x-3">
        <Text variant="body" weight="medium" as="h2" className="break-words">
          {heading}
        </Text>
        {onShowAll ? (
          <Button variant="link" size="inline-xs" onClick={onShowAll}>
            Show all charges
          </Button>
        ) : null}
      </span>
      <Text variant="small" tone="muted">
        {days ? `${days.label} · Newest first` : "Newest first"}
      </Text>
    </div>
  );
}

interface ShowEarlierProps {
  onClick: () => void;
}

function ShowEarlier({ onClick }: ShowEarlierProps) {
  return (
    <Button variant="link" size="inline-xs" onClick={onClick}>
      Show earlier
    </Button>
  );
}
