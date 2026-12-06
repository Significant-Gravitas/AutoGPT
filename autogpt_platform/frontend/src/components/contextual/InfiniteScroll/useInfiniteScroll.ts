import { environment } from "@/services/environment";
import { useEffect, useRef } from "react";

interface useInfiniteScrollProps {
  scrollThreshold: number;
  onLoadMore?: () => void;
  isFetchingNextPage: boolean;
  fetchNextPage: () => void;
  hasNextPage: boolean;
}

/**
 * Loads the next page when the end-of-list loader comes into view. Only the
 * IntersectionObserver says so: it knows the scroll area the list sits in,
 * where the window's height does not, so a loader below that area but within
 * the window counts as hidden. The observer is made again once each page has
 * loaded, and its first report says whether the new rows pushed the loader
 * out of view or more are needed to fill it.
 */
export const useInfiniteScroll = ({
  onLoadMore,
  hasNextPage,
  isFetchingNextPage,
  fetchNextPage,
  scrollThreshold,
}: useInfiniteScrollProps) => {
  const containerRef = useRef<HTMLDivElement>(null);
  const endOfListRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const loader = endOfListRef.current;
    if (
      !hasNextPage ||
      isFetchingNextPage ||
      !loader ||
      environment.isServerSide()
    )
      return;

    const observer = new IntersectionObserver(
      ([entry]) => {
        if (!entry?.isIntersecting) return;
        observer.disconnect();
        fetchNextPage();
        onLoadMore?.();
      },
      { rootMargin: `${scrollThreshold}px` },
    );
    observer.observe(loader);

    return () => observer.disconnect();
  }, [
    hasNextPage,
    isFetchingNextPage,
    fetchNextPage,
    onLoadMore,
    scrollThreshold,
  ]);

  return {
    containerRef,
    endOfListRef,
  };
};
