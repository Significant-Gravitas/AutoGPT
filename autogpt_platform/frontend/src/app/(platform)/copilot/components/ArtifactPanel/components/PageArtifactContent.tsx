"use client";

import { Page } from "@/app/(platform)/pages/components/Page/Page";
import { useGetPage } from "@/app/api/__generated__/endpoints/pages/pages";
import { okData } from "@/app/api/helpers";
import { Button } from "@/components/atoms/Button/Button";
import { ArtifactLoadError } from "./ArtifactLoadError";
import { ArtifactSkeleton } from "./ArtifactSkeleton";

interface Props {
  pageID: string;
}

/** The page as Pages draws it, with nothing running and no edit controls. */
export function PageArtifactContent({ pageID }: Props) {
  const query = useGetPage(pageID, undefined, {
    query: { retry: false, select: okData },
  });

  if (query.isLoading) return <ArtifactSkeleton />;
  if (!query.data) {
    return (
      <ArtifactLoadError
        message="This page isn't available. It may have been deleted."
        onRetry={() => void query.refetch()}
      />
    );
  }
  return (
    <div className="flex-1 overflow-y-auto p-4">
      <Page
        page={query.data}
        headerSlot={
          <Button
            as="NextLink"
            href={`/pages/${pageID}`}
            variant="outline"
            size="small"
            className="shrink-0"
          >
            Open in Pages
          </Button>
        }
      />
    </div>
  );
}
