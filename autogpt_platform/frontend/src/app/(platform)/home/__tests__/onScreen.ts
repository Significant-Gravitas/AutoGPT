/** An observer that sees every element at once, as cards drawn on a tall
 *  screen would be. Stub it with
 *  `vi.stubGlobal("IntersectionObserver", ShownAtOnce)`. */
export class ShownAtOnce {
  constructor(private callback: IntersectionObserverCallback) {}
  observe(element: Element) {
    this.callback(
      [
        {
          isIntersecting: true,
          intersectionRatio: 1,
          target: element,
        } as IntersectionObserverEntry,
      ],
      this as unknown as IntersectionObserver,
    );
  }
  disconnect() {}
  unobserve() {}
  takeRecords() {
    return [];
  }
}

interface Watch {
  element: Element;
  observer: ShownOnCue;
}

const watched: Watch[] = [];

/** An observer that sees an element only when the test scrolls it into
 *  view with `scrollIntoView(element)`. Stub it with
 *  `vi.stubGlobal("IntersectionObserver", ShownOnCue)`. */
export class ShownOnCue {
  constructor(readonly callback: IntersectionObserverCallback) {}
  observe(element: Element) {
    watched.push({ element, observer: this });
  }
  disconnect() {
    for (let index = watched.length - 1; index >= 0; index--) {
      if (watched[index].observer === this) watched.splice(index, 1);
    }
  }
  unobserve(element: Element) {
    const index = watched.findIndex(
      (watch) => watch.observer === this && watch.element === element,
    );
    if (index >= 0) watched.splice(index, 1);
  }
  takeRecords() {
    return [];
  }
}

/** Brings `element` on screen: every observer watching it, or a box around
 *  it, is told it is now in view, `ratio` of it (all by default). Firefox
 *  and Safari say a box is in view at any overlap, so a sliver reports
 *  `isIntersecting` too. Wrap the call in `act`. */
export function scrollIntoView(element: Element, ratio = 1) {
  for (const watch of [...watched]) {
    if (!watch.element.contains(element)) continue;
    watch.observer.callback(
      [
        {
          isIntersecting: ratio > 0,
          intersectionRatio: ratio,
          target: watch.element,
        } as IntersectionObserverEntry,
      ],
      watch.observer as unknown as IntersectionObserver,
    );
  }
}

/** Forgets every watch, between tests. */
export function forgetWatches() {
  watched.splice(0);
}
