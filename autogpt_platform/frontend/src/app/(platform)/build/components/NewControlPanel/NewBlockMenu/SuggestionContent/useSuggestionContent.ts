import { useGetV2GetBuilderSuggestions } from "@/app/api/__generated__/endpoints/default/default";
import { SuggestionsResponse } from "@/app/api/__generated__/models/suggestionsResponse";
import { dedupeRecentSearches } from "./helpers";

export const useSuggestionContent = () => {
  const { data, isLoading, isError, error, refetch } =
    useGetV2GetBuilderSuggestions({
      query: {
        select: (x) => {
          const suggestions = x.data as SuggestionsResponse;
          return {
            suggestions: {
              ...suggestions,
              recent_searches: dedupeRecentSearches(
                suggestions.recent_searches ?? [],
              ),
            },
            status: x.status,
          };
        },
      },
    });

  return { data, isLoading, isError, error, refetch };
};
