import { render } from "@/tests/integrations/test-utils";
import { afterEach, describe, expect, it, vi } from "vitest";
import { LoadMoreSentinel } from "../LoadMoreSentinel";

/** An observer that hands over several reports in one call, oldest first,
 *  as a busy browser does with the reports it queued. `inView` says, in
 *  order, whether the end of the list was in view in each. */
function reportsInOneCall(...inView: boolean[]) {
  return class {
    constructor(private callback: IntersectionObserverCallback) {}
    observe(target: Element) {
      this.callback(
        inView.map((isIntersecting) => ({
          isIntersecting,
          intersectionRatio: isIntersecting ? 1 : 0,
          target,
        })) as IntersectionObserverEntry[],
        this as unknown as IntersectionObserver,
      );
    }
    disconnect() {}
    unobserve() {}
    takeRecords() {
      return [];
    }
  };
}

function renderSentinel(onLoadMore: () => void) {
  render(
    <LoadMoreSentinel
      hasMore
      isLoading={false}
      onLoadMore={onLoadMore}
      view="list"
    />,
  );
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("Files list LoadMoreSentinel", () => {
  it("loads when the newest of several queued reports is in view", () => {
    vi.stubGlobal("IntersectionObserver", reportsInOneCall(false, true));
    const onLoadMore = vi.fn();

    renderSentinel(onLoadMore);

    expect(onLoadMore).toHaveBeenCalledTimes(1);
  });

  it("waits when the newest of several queued reports is out of view", () => {
    vi.stubGlobal("IntersectionObserver", reportsInOneCall(true, false));
    const onLoadMore = vi.fn();

    renderSentinel(onLoadMore);

    expect(onLoadMore).not.toHaveBeenCalled();
  });
});
