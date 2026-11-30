import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act, cleanup, render } from "@testing-library/react";
import { findScrollParent, useInfiniteScroll } from "../useInfiniteScroll";

interface ObserverInstance {
  callback: IntersectionObserverCallback;
  options: IntersectionObserverInit | undefined;
  observed: Element[];
  disconnect: ReturnType<typeof vi.fn>;
}

function Harness({
  hasNextPage,
  isFetchingNextPage,
  fetchNextPage,
  scrollThreshold = 20,
}: {
  hasNextPage: boolean;
  isFetchingNextPage: boolean;
  fetchNextPage: () => void;
  scrollThreshold?: number;
}) {
  const { containerRef, endOfListRef } = useInfiniteScroll({
    hasNextPage,
    isFetchingNextPage,
    fetchNextPage,
    scrollThreshold,
  });

  return (
    <div ref={containerRef}>
      <div data-testid="sentinel" ref={endOfListRef} />
    </div>
  );
}

describe("useInfiniteScroll", () => {
  let observers: ObserverInstance[];

  beforeEach(() => {
    vi.useFakeTimers();
    observers = [];

    class MockIntersectionObserver implements IntersectionObserver {
      readonly root: Element | Document | null;
      readonly rootMargin: string;
      readonly thresholds: readonly number[];

      constructor(
        callback: IntersectionObserverCallback,
        options?: IntersectionObserverInit,
      ) {
        this.root = options?.root ?? null;
        this.rootMargin = options?.rootMargin ?? "0px";
        this.thresholds = [0];
        observers.push({
          callback,
          options,
          observed: [],
          disconnect: this.disconnect,
        });
      }

      observe = (target: Element) => {
        observers[observers.length - 1]?.observed.push(target);
      };

      unobserve = vi.fn();
      disconnect = vi.fn();
      takeRecords = () => [];
    }

    vi.stubGlobal("IntersectionObserver", MockIntersectionObserver);
  });

  afterEach(() => {
    cleanup();
    vi.useRealTimers();
    vi.unstubAllGlobals();
  });

  it("uses the nearest scrollable ancestor as observer root and ignores window viewport fallback", () => {
    const fetchNextPage = vi.fn();
    const { container } = render(
      <div data-testid="scroll-root" style={{ overflowY: "auto" }}>
        <Harness
          hasNextPage={true}
          isFetchingNextPage={false}
          fetchNextPage={fetchNextPage}
          scrollThreshold={20}
        />
      </div>,
    );

    const scrollRoot = container.querySelector('[data-testid="scroll-root"]');
    expect(observers).toHaveLength(1);
    expect(observers[0].options?.root).toBe(scrollRoot);
    expect(observers[0].options?.rootMargin).toBe("20px");

    const sentinel = container.querySelector(
      '[data-testid="sentinel"]',
    ) as HTMLElement;
    vi.spyOn(sentinel, "getBoundingClientRect").mockReturnValue({
      top: 794,
      bottom: 830,
      left: 0,
      right: 100,
      width: 100,
      height: 36,
      x: 0,
      y: 794,
      toJSON: () => ({}),
    });

    // Simulate sentinel below the scroll container even though rect.top < window.innerHeight.
    act(() => {
      observers[0].callback(
        [
          {
            isIntersecting: false,
            target: sentinel,
          } as unknown as IntersectionObserverEntry,
        ],
        {} as IntersectionObserver,
      );
      vi.advanceTimersByTime(500);
    });

    expect(fetchNextPage).not.toHaveBeenCalled();
  });

  it("fetches next page only when observer reports intersecting", () => {
    const fetchNextPage = vi.fn();
    const { container } = render(
      <Harness
        hasNextPage={true}
        isFetchingNextPage={false}
        fetchNextPage={fetchNextPage}
      />,
    );

    const sentinel = container.querySelector(
      '[data-testid="sentinel"]',
    ) as HTMLElement;

    act(() => {
      observers[0].callback(
        [
          {
            isIntersecting: true,
            target: sentinel,
          } as unknown as IntersectionObserverEntry,
        ],
        {} as IntersectionObserver,
      );
    });

    expect(fetchNextPage).toHaveBeenCalledTimes(1);
  });

  it("returns null from findScrollParent when no scrollable ancestor exists", () => {
    const wrapper = document.createElement("div");
    const child = document.createElement("div");
    wrapper.appendChild(child);
    document.body.appendChild(wrapper);

    expect(findScrollParent(child)).toBeNull();
    wrapper.remove();
  });
});
