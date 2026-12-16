import type { ReactNode } from "react";

// Module stubs for the chat task tests. Kept apart from the harness, which
// imports the chat: a stub's factory that imported the chat would wait on
// itself.

export const flags = { tasks: true };

export const flagMock = async (
  importOriginal: () => Promise<
    typeof import("@/services/feature-flags/use-get-flag")
  >,
) => {
  const actual = await importOriginal();
  return {
    ...actual,
    useGetFlag: (flag: string) =>
      flag === actual.Flag.EXPERT_TASKS ? flags.tasks : false,
  };
};

/** What the chat's scroll area was asked, in order: "release" when it let
 *  go of its end, "scroll" when it was asked to move somewhere (or something
 *  scrolled into view). */
export const scrollLog: string[] = [];

/** Each scroll the chat's scroll area was asked for, by offset, with how to
 *  get there. The windowed transcript's own position syncs, which name no
 *  way to get there, are left out. */
export const scrollAreaScrolls: ScrollToOptions[] = [];

function stopScroll() {
  scrollLog.push("release");
}

/** The chat's scroll area, at the top of the page, holding the chat: a
 *  scroll by offset is recorded, and what it holds is found in the page. */
function scrollArea() {
  return {
    scrollHeight: 100,
    scrollTop: 0,
    clientHeight: 500,
    firstElementChild: null,
    getBoundingClientRect: () => new DOMRect(0, 0, 800, 500),
    querySelector: (selector: string) => document.querySelector(selector),
    querySelectorAll: (selector: string) => document.querySelectorAll(selector),
    scrollTo(options: ScrollToOptions) {
      if (options.behavior === undefined) return;
      scrollAreaScrolls.push(options);
      scrollLog.push("scroll");
    },
  };
}

/** What each jump scrolled the chat's scroll area to, in order. */
export const scrolledTo: Element[] = [];

/** The jump's offset helper, recording its target: which element the chat
 *  scrolled to, now that only the scroll area moves. */
export const jumpHighlightMock = async (
  importOriginal: () => Promise<
    typeof import("../../ExpertTaskCard/jumpHighlight")
  >,
) => {
  const actual = await importOriginal();
  return {
    ...actual,
    chatScrollTopFor(target: Element, scroller: HTMLElement) {
      scrolledTo.push(target);
      return actual.chatScrollTopFor(target, scroller);
    },
  };
};

export const stickToBottomMock = {
  useStickToBottomContext: () => ({
    scrollRef: { current: scrollArea() },
    stopScroll,
  }),
};

export const conversationMock = {
  Conversation: ({ children }: { children: ReactNode }) => (
    <div>{children}</div>
  ),
  ConversationContent: ({
    children,
    scrollClassName,
  }: {
    children: ReactNode;
    scrollClassName?: string;
  }) => (
    <div data-testid="chat-scroller" className={scrollClassName}>
      {children}
    </div>
  ),
  ConversationScrollButton: () => null,
};

export const chainMock = {
  ChainMessageParts: ({
    parts,
  }: {
    parts: { type: string; text?: string }[];
  }) => <div>{parts.map((part) => part.text ?? "").join("")}</div>,
};

export const actionsMock = { AssistantMessageActions: () => null };

/** An observer that sees every element at once, as a card on screen would
 *  be. Stub it with `vi.stubGlobal("IntersectionObserver", ShownAtOnce)`. */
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
}

/** An observer that reports twice in one call, off screen and then on, as
 *  a browser busy drawing the chat hands over both of its reports at once
 *  when the chat scrolls a card into view. Stub it with
 *  `vi.stubGlobal("IntersectionObserver", ShownInLaterReport)`. */
export class ShownInLaterReport {
  constructor(private callback: IntersectionObserverCallback) {}
  observe(element: Element) {
    this.callback(
      [
        { isIntersecting: false, intersectionRatio: 0.14, target: element },
        { isIntersecting: true, intersectionRatio: 0.93, target: element },
      ] as IntersectionObserverEntry[],
      this as unknown as IntersectionObserver,
    );
  }
  disconnect() {}
  unobserve() {}
}
