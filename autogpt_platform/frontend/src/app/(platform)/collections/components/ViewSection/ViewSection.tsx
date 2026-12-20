"use client";

import { CollectionSection } from "@/app/(platform)/pages/components/Page/components/CollectionSection";
import { resolveCollectionView } from "@/app/api/__generated__/endpoints/collections/collections";
import type { PageCollectionBoard } from "@/app/api/__generated__/models/pageCollectionBoard";
import type { PageCollectionCards } from "@/app/api/__generated__/models/pageCollectionCards";
import type { PageCollectionChart } from "@/app/api/__generated__/models/pageCollectionChart";
import type { ViewSpec } from "@/app/api/__generated__/models/viewSpec";
import { okData } from "@/app/api/helpers";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";
import { keepPreviousData, useQuery } from "@tanstack/react-query";

interface Props {
  collectionID: string;
  spec: ViewSpec;
}

type Drawn = PageCollectionBoard | PageCollectionCards | PageCollectionChart;

/** A board, cards or chart view, drawn the way a page draws the same rows. */
export function ViewSection({ collectionID, spec }: Props) {
  const drawn = useQuery({
    // Under /api/collections, so a row write refreshes it with the table.
    queryKey: [`/api/collections/${collectionID}/views/resolve`, spec],
    queryFn: async () =>
      okData(await resolveCollectionView(collectionID, { view: spec })) as
        | Drawn
        | undefined,
    placeholderData: keepPreviousData,
  });
  if (drawn.isError) {
    return (
      <ErrorCard
        context="this view"
        responseError={{ message: drawn.error.message }}
        onRetry={() => void drawn.refetch()}
      />
    );
  }
  if (!drawn.data) return <Skeleton className="h-64 w-full rounded-2xl" />;
  return (
    <CollectionSection
      section={drawn.data}
      live={{
        pageKey: `collection-${collectionID}`,
        onRunStarted: () => undefined,
        onReviewed: () => undefined,
      }}
    />
  );
}
