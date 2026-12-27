import { cn } from "@/lib/utils";
import { blockMenuButtonBase } from "../style";
import { Text } from "@/components/atoms/Text/Text";
import React, { Fragment } from "react";
import { IntegrationBlock } from "../IntergrationBlock";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { useIntegrationBlocks } from "./useIntegrationBlocks";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";
import { integrationIconSrc } from "@/components/molecules/IntegrationLogo/helpers";
import { InfiniteScroll } from "@/components/contextual/InfiniteScroll/InfiniteScroll";
import { useBlockMenuStore } from "../../../../stores/blockMenuStore";
import { useShallow } from "zustand/react/shallow";

export const IntegrationBlocks = () => {
  const { integration, setIntegration } = useBlockMenuStore(
    useShallow((state) => ({
      integration: state.integration,
      setIntegration: state.setIntegration,
    })),
  );
  const {
    allBlocks,
    status,
    totalBlocks,
    blocksLoading,
    hasNextPage,
    isFetchingNextPage,
    fetchNextPage,
    error,
    refetch,
  } = useIntegrationBlocks();

  if (blocksLoading) {
    return (
      <div className="w-full space-y-3 p-4">
        {Array.from({ length: 3 }).map((_, blockIndex) => (
          <Fragment key={blockIndex}>
            {blockIndex > 0 && <Skeleton className="my-4 h-[1px] w-full" />}
            {[0, 1, 2].map((index) => (
              <IntegrationBlock.Skeleton key={`${blockIndex}-${index}`} />
            ))}
          </Fragment>
        ))}
      </div>
    );
  }

  if (error) {
    return (
      <div className="h-full p-4">
        <ErrorCard
          isSuccess={false}
          responseError={error || undefined}
          httpError={{
            status: status,
            statusText: "Request failed",
            message: (error?.detail as string) || "An error occurred",
          }}
          context="block menu"
          onRetry={() => refetch()}
        />
      </div>
    );
  }

  return (
    <InfiniteScroll
      isFetchingNextPage={isFetchingNextPage}
      fetchNextPage={fetchNextPage}
      hasNextPage={hasNextPage}
    >
      <div className="space-y-2.5">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-1">
            <button
              type="button"
              className={cn(
                blockMenuButtonBase,
                "h-9 p-0 text-foreground-emphasis underline-offset-4 hover:underline",
              )}
              onClick={() => {
                setIntegration(undefined);
              }}
            >
              <Text variant="body" weight="medium" as="span" tone="inherit">
                Integrations
              </Text>
            </button>
            <Text variant="body" weight="medium" tone="emphasis">
              /
            </Text>
            <Text variant="body" weight="medium" tone="emphasis">
              {integration}
            </Text>
          </div>
          <span className="flex h-[1.375rem] w-[1.6875rem] items-center justify-center rounded-pill bg-surface-hover p-1.5">
            <Text variant="body" as="span" tone="muted" className="block">
              {totalBlocks}
            </Text>
          </span>
        </div>
        <div className="space-y-3">
          {allBlocks.map((block) => (
            <IntegrationBlock
              key={block.id}
              title={block.name}
              description={block.description}
              blockData={block}
              icon_url={integrationIconSrc(integration ?? "") ?? undefined}
            />
          ))}
        </div>
      </div>
    </InfiniteScroll>
  );
};
