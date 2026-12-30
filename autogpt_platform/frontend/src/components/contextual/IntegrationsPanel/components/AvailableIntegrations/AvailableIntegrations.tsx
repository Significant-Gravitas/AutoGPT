"use client";

import { ReadOnlyReasonTooltip } from "@/app/(platform)/library/agents/[id]/components/NewAgentLibraryView/components/ReadOnlyReasonTooltip";
import { Button } from "@/components/atoms/Button/Button";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";
import { ProviderRow } from "../ConnectServiceDialog/components/ProviderRow";
import { useAvailableIntegrations } from "./useAvailableIntegrations";

interface Props {
  query: string;
  onSelect: (providerId: string) => void;
  /** Why nothing can be connected now; null while it can. */
  offReason?: string | null;
}

export function AvailableIntegrations({
  query,
  onSelect,
  offReason = null,
}: Props) {
  const catalog = useAvailableIntegrations(query);

  return (
    <section
      aria-labelledby="available-integrations-heading"
      className="flex flex-col gap-4 pt-6 pb-6"
    >
      <div className="flex flex-col gap-1 px-4">
        <Text
          variant="small"
          weight="medium"
          as="h2"
          id="available-integrations-heading"
          tone="secondary"
          transform="uppercase"
          tracking="eyebrow"
        >
          Available integrations
        </Text>
        <Text variant="small" tone="muted">
          Connect your services, including official vendor integrations. Some
          services need additional setup.
        </Text>
      </div>
      {catalog.isLoading ? (
        <div className="grid gap-3 sm:grid-cols-2">
          {[0, 1, 2, 3].map((id) => (
            <Skeleton key={id} className="h-20 rounded-xl" />
          ))}
        </div>
      ) : catalog.isError ? (
        <ErrorCard
          context="available integrations"
          responseError={
            catalog.error instanceof Error
              ? { message: catalog.error.message }
              : undefined
          }
          onRetry={() => catalog.refetch()}
        />
      ) : (
        <>
          <ul className="grid gap-3 sm:grid-cols-2">
            {catalog.providers.map((provider) => (
              <li key={provider.id} className="min-w-0">
                <ReadOnlyReasonTooltip reason={offReason}>
                  <ProviderRow
                    provider={provider}
                    onSelect={onSelect}
                    isDisabled={offReason !== null}
                  />
                </ReadOnlyReasonTooltip>
              </li>
            ))}
          </ul>
          <div className="px-4">
            <Text variant="small" tone="muted" role="status">
              {catalog.total === 0
                ? query.trim()
                  ? "No available services match your search."
                  : "No available services."
                : `${catalog.providers.length} of ${catalog.total} services`}
            </Text>
          </div>
          {catalog.hasMore && (
            <Button variant="secondary" size="small" onClick={catalog.showMore}>
              Show more services
            </Button>
          )}
        </>
      )}
    </section>
  );
}
