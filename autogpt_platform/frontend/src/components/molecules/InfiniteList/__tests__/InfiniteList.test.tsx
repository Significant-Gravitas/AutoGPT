import { render, screen } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { useState } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { InfiniteList } from "../InfiniteList";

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

afterEach(() => {
  vi.unstubAllGlobals();
});

interface Item {
  id: string;
}

function Row({ item }: { item: Item }) {
  const [note, setNote] = useState("");
  return (
    <input
      aria-label={item.id}
      value={note}
      onChange={(event) => setNote(event.target.value)}
    />
  );
}

function List({ items, keyed }: { items: Item[]; keyed: boolean }) {
  return (
    <InfiniteList
      items={items}
      hasMore={false}
      onEndReached={() => undefined}
      getKey={keyed ? (item) => item.id : undefined}
      renderItem={(item) => <Row item={item} />}
    />
  );
}

describe("InfiniteList", () => {
  it("keeps each row's state with its item when an item is prepended", async () => {
    const { rerender } = render(<List keyed items={[{ id: "b" }]} />);
    const rowB = screen.getByLabelText("b");
    await userEvent.type(rowB, "kept");

    rerender(<List keyed items={[{ id: "a" }, { id: "b" }]} />);

    expect(screen.getByLabelText("b")).toBe(rowB);
    expect(screen.getByLabelText<HTMLInputElement>("b").value).toBe("kept");
    expect(screen.getByLabelText<HTMLInputElement>("a").value).toBe("");
  });

  it("keys rows by position when no getKey is given", async () => {
    const { rerender } = render(<List keyed={false} items={[{ id: "b" }]} />);
    await userEvent.type(screen.getByLabelText("b"), "moved");

    rerender(<List keyed={false} items={[{ id: "a" }, { id: "b" }]} />);

    expect(screen.getByLabelText<HTMLInputElement>("a").value).toBe("moved");
  });

  it("loads more when the newest of several queued reports is in view", () => {
    vi.stubGlobal("IntersectionObserver", reportsInOneCall(false, true));
    const onEndReached = vi.fn();

    render(
      <InfiniteList
        items={[{ id: "a" }]}
        hasMore
        onEndReached={onEndReached}
        renderItem={(item) => <Row item={item} />}
      />,
    );

    expect(onEndReached).toHaveBeenCalledTimes(1);
  });

  it("waits when the newest of several queued reports is out of view", () => {
    vi.stubGlobal("IntersectionObserver", reportsInOneCall(true, false));
    const onEndReached = vi.fn();

    render(
      <InfiniteList
        items={[{ id: "a" }]}
        hasMore
        onEndReached={onEndReached}
        renderItem={(item) => <Row item={item} />}
      />,
    );

    expect(onEndReached).not.toHaveBeenCalled();
  });
});
