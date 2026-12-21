import { useGetV2ListLibraryAgentsInfinite } from "@/app/api/__generated__/endpoints/library/library";
import { LibraryAgentSort } from "@/app/api/__generated__/models/libraryAgentSort";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { getPaginationNextPageNumber, unpaginate } from "@/app/api/helpers";
import { getBuilderHref } from "@/app/(platform)/build/helpers/builderHref";
import { useDebouncedValue } from "@/hooks/useDebouncedValue";
import { useRouter } from "next/navigation";
import { useState } from "react";

export const SEARCH_DELAY_MS = 250;
const PAGE_SIZE = 20;

export function useOpenWorkflowMenu() {
  const router = useRouter();
  const [isOpen, setIsOpen] = useState(false);
  const [searchQuery, setSearchQuery] = useState("");
  const searchTerm = useDebouncedValue(searchQuery.trim(), SEARCH_DELAY_MS);

  const {
    data,
    fetchNextPage,
    hasNextPage,
    isFetchingNextPage,
    isLoading,
    isError,
    refetch,
  } = useGetV2ListLibraryAgentsInfinite(
    {
      page: 1,
      page_size: PAGE_SIZE,
      is_hidden: false,
      // Most recently edited first, the order people look for "the one I was
      // just working on".
      sort_by: LibraryAgentSort.updatedAt,
      ...(searchTerm ? { search_term: searchTerm } : {}),
    },
    {
      query: {
        enabled: isOpen,
        getNextPageParam: getPaginationNextPageNumber,
      },
    },
  );

  // Only the user's own: the builder opens anyone else's workflow read-only,
  // where this control is hidden. The Library's "Edit workflow" link makes the
  // same check.
  const workflows: LibraryAgent[] = data
    ? unpaginate(data, "agents").filter((workflow) => workflow.can_access_graph)
    : [];

  function handleOpenChange(open: boolean) {
    setIsOpen(open);
    if (!open) setSearchQuery("");
  }

  function openWorkflow(workflow: LibraryAgent) {
    handleOpenChange(false);
    router.push(getBuilderHref(workflow.graph_id));
  }

  return {
    isOpen,
    handleOpenChange,
    searchQuery,
    setSearchQuery,
    isSearching: searchQuery.trim() !== searchTerm,
    workflows,
    isLoading,
    isError,
    // A page can hold none of the user's own, so the list is empty only once
    // the last page is in.
    isEmpty: !isLoading && !isError && workflows.length === 0 && !hasNextPage,
    refetch,
    hasNextPage: Boolean(hasNextPage),
    isFetchingNextPage,
    fetchNextPage,
    openWorkflow,
  };
}
