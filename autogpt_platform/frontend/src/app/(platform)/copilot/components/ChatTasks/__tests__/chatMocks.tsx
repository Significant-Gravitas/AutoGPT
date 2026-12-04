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
