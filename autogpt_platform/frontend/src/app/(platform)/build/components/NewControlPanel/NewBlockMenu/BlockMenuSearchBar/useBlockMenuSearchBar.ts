import debounce from "lodash/debounce";
import { useCallback, useEffect, useRef, useState } from "react";
import { useBlockMenuStore } from "../../../../stores/blockMenuStore";
import { useShallow } from "zustand/react/shallow";
import { getQueryClient } from "@/lib/react-query/queryClient";
import { useBlockSearchOffReason } from "../hooks/useBlockSearchOffReason";
import { getGetV2GetBuilderSuggestionsQueryKey } from "@/app/api/__generated__/endpoints/default/default";

const SEARCH_DEBOUNCE_MS = 300;

export const useBlockMenuSearchBar = () => {
  const inputRef = useRef<HTMLInputElement>(null);
  const offReason = useBlockSearchOffReason();
  const [localQuery, setLocalQuery] = useState("");
  const { setSearchQuery, setSearchId, searchQuery } = useBlockMenuStore(
    useShallow((state) => ({
      setSearchQuery: state.setSearchQuery,
      setSearchId: state.setSearchId,
      searchQuery: state.searchQuery,
    })),
  );
  const queryClient = getQueryClient();

  // Every workspace's suggestions, so this stays the same when the workspace
  // loads: a new one rebuilds the debounced search below, which cancels the
  // search the person just typed.
  const clearSearchSession = useCallback(() => {
    setSearchId(undefined);
    queryClient.invalidateQueries({
      queryKey: getGetV2GetBuilderSuggestionsQueryKey(),
    });
  }, [queryClient, setSearchId]);

  const debouncedSetSearchQuery = useCallback(
    debounce((value: string) => {
      setSearchQuery(value);
      if (value.length === 0) {
        clearSearchSession();
      }
    }, SEARCH_DEBOUNCE_MS),
    [clearSearchSession, setSearchQuery],
  );

  useEffect(() => {
    return () => {
      debouncedSetSearchQuery.cancel();
    };
  }, [debouncedSetSearchQuery]);

  const handleClear = () => {
    setLocalQuery("");
    setSearchQuery("");
    clearSearchSession();
    debouncedSetSearchQuery.cancel();
  };

  useEffect(() => {
    setLocalQuery(searchQuery);
  }, [searchQuery]);

  return {
    handleClear,
    inputRef,
    offReason,
    localQuery,
    setLocalQuery,
    debouncedSetSearchQuery,
  };
};
