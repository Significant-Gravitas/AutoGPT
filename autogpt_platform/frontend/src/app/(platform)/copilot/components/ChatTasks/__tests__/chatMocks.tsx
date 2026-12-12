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
 *  go of its end, "scroll" when something scrolled into view. */
export const scrollLog: string[] = [];

function stopScroll() {
  scrollLog.push("release");
}

export const stickToBottomMock = {
  useStickToBottomContext: () => ({
    scrollRef: {
      current: { scrollHeight: 100, scrollTop: 0, clientHeight: 500 },
    },
    stopScroll,
  }),
};

export const conversationMock = {
  Conversation: ({ children }: { children: ReactNode }) => (
    <div>{children}</div>
  ),
  ConversationContent: ({ children }: { children: ReactNode }) => (
    <div>{children}</div>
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
