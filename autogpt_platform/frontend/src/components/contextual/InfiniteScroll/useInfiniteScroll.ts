import { environment } from "@/services/environment";
import { useCallback, useEffect, useRef, useState } from "react";

interface useInfiniteScrollProps {
  scrollThreshold: number;
  onLoadMore?: () => void;
  isFetchingNextPage: boolean;
  fetchNextPage: () => void;
  hasNextPage: boolean;
}

export function findScrollParent(
  element: HTMLElement | null,
): HTMLElement | null {
  let current = element?.parentElement ?? null;
  while (
    current &&
    current !== document.body &&
    current !== document.documentElement
  ) {
    const { overflowY, overflow } = window.getComputedStyle(current);
    if (/auto|scroll|overlay/.test(overflowY || overflow)) {
      return current;
    }
    current = current.parentElement;
  }
  return null;
}

export const useInfiniteScroll = ({
  onLoadMore,
  hasNextPage,
  isFetchingNextPage,
  fetchNextPage,
  scrollThreshold,
}: useInfiniteScrollProps) => {
  const containerRef = useRef<HTMLDivElement>(null);
  const endOfListRef = useRef<HTMLDivElement>(null);
  const [isInView, setIsInView] = useState(false);
  const isLoadingRef = useRef(false);

  const loadMore = useCallback(async () => {
    if (hasNextPage && !isFetchingNextPage && !isLoadingRef.current) {
      isLoadingRef.current = true;
      try {
        fetchNextPage();
        onLoadMore?.();
      } finally {
        isLoadingRef.current = false;
      }
    }
  }, [hasNextPage, isFetchingNextPage, fetchNextPage, onLoadMore]);

  useEffect(() => {
    if (!hasNextPage || !endOfListRef.current || environment.isServerSide()) {
      setIsInView(false);
      return;
    }

    const root = findScrollParent(endOfListRef.current);
    const observer = new IntersectionObserver(
      (entries) => {
        const [entry] = entries;
        if (entry) {
          setIsInView(entry.isIntersecting);
        }
      },
      {
        root,
        rootMargin: `${scrollThreshold}px`,
      },
    );

    observer.observe(endOfListRef.current);

    return () => {
      observer.disconnect();
      setIsInView(false);
    };
  }, [hasNextPage, scrollThreshold]);

  useEffect(() => {
    if (isInView && hasNextPage && !isLoadingRef.current) {
      loadMore();
    }
  }, [isInView, hasNextPage, loadMore]);

  return {
    containerRef,
    endOfListRef,
  };
};
