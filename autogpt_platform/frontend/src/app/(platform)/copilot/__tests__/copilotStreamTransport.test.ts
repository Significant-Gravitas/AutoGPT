import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

// Drives the devtool gate. Defaults to off so the bulk of these tests
// exercise the plain fetch path rather than the usage-capturing wrapper.
const isDevelopmentBuild = vi.fn(() => false);

vi.mock("@/services/environment", () => ({
  environment: {
    getAGPTServerBaseUrl: () => "http://test.local",
    isDevelopmentBuild: () => isDevelopmentBuild(),
    isDev: () => false,
  },
}));

vi.mock("../helpers", () => ({
  getCopilotAuthHeaders: async () => ({ "x-test": "auth" }),
}));

const createUsageCapturingFetch = vi.fn((_sessionId: string) => vi.fn());

vi.mock("../tokenDevtool/usageTap", () => ({
  createUsageCapturingFetch: (sessionId: string) =>
    createUsageCapturingFetch(sessionId),
}));

import { ApiError } from "@/lib/autogpt-server-api/helpers";
import { createCopilotTransport } from "../copilotStreamTransport";
import { buildKickoffMessage } from "../expertKickoff";

const validateSession = vi.hoisted(() => vi.fn().mockResolvedValue(true));

vi.mock("@/lib/auth/hooks/useAuthStore", () => ({
  useAuthStore: { getState: () => ({ validateSession }) },
}));

beforeEach(() => {
  isDevelopmentBuild.mockReturnValue(false);
  createUsageCapturingFetch.mockClear();
});

afterEach(() => {
  vi.unstubAllEnvs();
});

const UUID_RE =
  /^[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i;

function makeRefs() {
  return {
    copilotModeRef: { current: undefined },
    copilotModelRef: { current: undefined },
    tenantScopeRef: { current: undefined },
  };
}

function lastMessage(text: string, metadata?: unknown) {
  return [
    {
      id: "ai-sdk-generated-id",
      role: "user" as const,
      parts: [{ type: "text" as const, text }],
      metadata,
    },
  ];
}

describe("copilotStreamTransport devtool wiring", () => {
  it("installs the usage-capturing fetch when the devtool gate is on", () => {
    vi.stubEnv("NEXT_PUBLIC_TOKEN_DEVTOOL", "true");
    isDevelopmentBuild.mockReturnValue(true);

    createCopilotTransport({ sessionId: "s-1", ...makeRefs() });

    expect(createUsageCapturingFetch).toHaveBeenCalledWith("s-1");
  });

  it("leaves fetch alone when the devtool gate is off", () => {
    createCopilotTransport({ sessionId: "s-1", ...makeRefs() });

    expect(createUsageCapturingFetch).not.toHaveBeenCalled();
  });
});

describe("copilotStreamTransport refusals", () => {
  it("keeps a 402's status, so the chat can offer plans", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response(
          JSON.stringify({
            detail:
              "A subscription is required to use this feature. Upgrade to continue.",
          }),
          { status: 402, headers: { "Content-Type": "application/json" } },
        ),
      ),
    );
    try {
      const transport = createCopilotTransport({
        sessionId: "sess-no-plan",
        ...makeRefs(),
      });
      const sent = transport.sendMessages({
        trigger: "submit-message",
        chatId: "sess-no-plan",
        messageId: undefined,
        messages: lastMessage("one more thing"),
        abortSignal: undefined,
      });

      await expect(sent).rejects.toBeInstanceOf(ApiError);
      await expect(sent).rejects.toMatchObject({
        status: 402,
        message:
          "A subscription is required to use this feature. Upgrade to continue.",
      });
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it("checks the session with the auth backend when the one behind the token has ended", async () => {
    const replace = vi.fn();
    vi.stubGlobal("location", { pathname: "/copilot", replace });
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response(
          JSON.stringify({
            detail: { code: "session_revoked", message: "Session ended" },
          }),
          { status: 401, headers: { "Content-Type": "application/json" } },
        ),
      ),
    );
    try {
      const transport = createCopilotTransport({
        sessionId: "sess-ended",
        ...makeRefs(),
      });
      await transport
        .sendMessages({
          trigger: "submit-message",
          chatId: "sess-ended",
          messageId: undefined,
          messages: lastMessage("hello"),
          abortSignal: undefined,
        })
        .catch(() => undefined);

      await vi.waitFor(() =>
        expect(validateSession).toHaveBeenCalledWith({ force: true }),
      );
      expect(replace).not.toHaveBeenCalled();
    } finally {
      vi.unstubAllGlobals();
    }
  });
});

describe("copilotStreamTransport.prepareSendMessagesRequest", () => {
  it("reaches fetch when crypto.randomUUID is unavailable on a LAN HTTP origin", async () => {
    const originalCrypto = globalThis.crypto;
    const fetchReached = new Error("fetch reached");
    const fetchMock = vi.fn().mockRejectedValue(fetchReached);
    vi.stubGlobal("crypto", {
      getRandomValues: originalCrypto.getRandomValues.bind(originalCrypto),
    });
    vi.stubGlobal("fetch", fetchMock);

    try {
      const transport = createCopilotTransport({
        sessionId: "sess-lan-http",
        ...makeRefs(),
      });

      await expect(
        transport.sendMessages({
          trigger: "submit-message",
          chatId: "sess-lan-http",
          messageId: undefined,
          messages: lastMessage("hello from a phone"),
          abortSignal: undefined,
        }),
      ).rejects.toBe(fetchReached);
      expect(fetchMock).toHaveBeenCalledOnce();
      expect(fetchMock).toHaveBeenCalledWith(
        "http://test.local/api/chat/sessions/sess-lan-http/stream",
        expect.objectContaining({ method: "POST" }),
      );
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it("attaches a freshly generated UUIDv4 as message_id on every body", async () => {
    const transport = createCopilotTransport({
      sessionId: "sess-1",
      ...makeRefs(),
    });
    // The transport stores the prepared closure on the underlying object;
    // exercise it directly through the public ChatTransport surface.
    const body1 = await (
      transport as unknown as {
        prepareSendMessagesRequest: (args: {
          messages: ReturnType<typeof lastMessage>;
        }) => Promise<{ body: { message_id?: string } }>;
      }
    ).prepareSendMessagesRequest({ messages: lastMessage("hi") });
    expect(body1.body.message_id).toMatch(UUID_RE);
  });

  it("sends the tier the picker holds, so the turn runs on what was chosen", async () => {
    // Regression: the tier was gated on CHAT_MODE_OPTION on the way to the
    // request while the picker that sets it was not gated at all. With the
    // flag off the control still moved and the turn still ran on the other
    // tier -- the label said Advanced and the reply came back from the
    // Balanced model. Whatever the ref holds has to reach the body.
    const transport = createCopilotTransport({
      sessionId: "sess-tier",
      ...makeRefs(),
      copilotModelRef: { current: "advanced" as const },
    });
    const prepared = await (
      transport as unknown as {
        prepareSendMessagesRequest: (args: {
          messages: ReturnType<typeof lastMessage>;
        }) => Promise<{ body: { model?: string | null } }>;
      }
    ).prepareSendMessagesRequest({ messages: lastMessage("hi") });
    expect(prepared.body.model).toBe("advanced");
  });

  it("sends a null tier when nothing is chosen, leaving the call to the server", async () => {
    const transport = createCopilotTransport({
      sessionId: "sess-tier-default",
      ...makeRefs(),
    });
    const prepared = await (
      transport as unknown as {
        prepareSendMessagesRequest: (args: {
          messages: ReturnType<typeof lastMessage>;
        }) => Promise<{ body: { model?: string | null } }>;
      }
    ).prepareSendMessagesRequest({ messages: lastMessage("hi") });
    expect(prepared.body.model).toBeNull();
  });

  it(
    "emits a different message_id per call so distinct user clicks dedupe " +
      "as distinct sends server-side",
    async () => {
      const transport = createCopilotTransport({
        sessionId: "sess-1",
        ...makeRefs(),
      });
      const prep = (
        transport as unknown as {
          prepareSendMessagesRequest: (args: {
            messages: ReturnType<typeof lastMessage>;
          }) => Promise<{ body: { message_id?: string } }>;
        }
      ).prepareSendMessagesRequest;

      const a = await prep({ messages: lastMessage("hi") });
      const b = await prep({ messages: lastMessage("hi") });
      expect(a.body.message_id).not.toBe(b.body.message_id);
    },
  );

  it(
    "does NOT pass message_id via AI SDK messageId on sendMessage — " +
      "messageId is replace-mode and would break optimistic render",
    async () => {
      // This is a contract check: the transport reads ``last.id`` (AI SDK's
      // auto-generated id) but must NOT use it as the dedup key, because
      // AI SDK's optimistic-render path treats ``messageId`` on
      // ``sendMessage`` as "edit the existing message with that id".  Since
      // useSendMessage no longer threads a custom messageId, ``last.id`` is
      // an SDK-internal nanoid that's unrelated to our dedup UUID.
      const transport = createCopilotTransport({
        sessionId: "sess-1",
        ...makeRefs(),
      });
      const prep = (
        transport as unknown as {
          prepareSendMessagesRequest: (args: {
            messages: ReturnType<typeof lastMessage>;
          }) => Promise<{ body: { message_id?: string } }>;
        }
      ).prepareSendMessagesRequest;

      const out = await prep({ messages: lastMessage("hi") });
      expect(out.body.message_id).toMatch(UUID_RE);
      // ``last.id`` is "ai-sdk-generated-id" — must NOT be used as message_id.
      expect(out.body.message_id).not.toBe("ai-sdk-generated-id");
    },
  );
});

describe("copilotStreamTransport — expert kickoff routing", () => {
  const EXPERT_ID = "3f8b0f7e-9f30-4a3b-a6a1-000000000001";

  function prep(transport: ReturnType<typeof createCopilotTransport>) {
    return (
      transport as unknown as {
        prepareSendMessagesRequest: (args: {
          messages: Array<{
            id: string;
            role: "user" | "assistant";
            parts: Array<{ type: "text"; text: string }>;
            metadata?: unknown;
          }>;
        }) => Promise<{
          body: { message_id?: string; expert_kickoff?: boolean };
        }>;
      }
    ).prepareSendMessagesRequest;
  }

  it("marks kickoff requests while leaving the canonical id to the server", async () => {
    const transport = createCopilotTransport({
      sessionId: "sess-1",
      ...makeRefs(),
    });
    const kickoff = buildKickoffMessage(EXPERT_ID);

    const tabA = await prep(transport)({
      messages: lastMessage(kickoff.text, kickoff.metadata),
    });
    const tabB = await prep(transport)({
      messages: lastMessage(kickoff.text, kickoff.metadata),
    });

    expect(tabA.body.expert_kickoff).toBe(true);
    expect(tabA.body.message_id).toMatch(UUID_RE);
    expect(tabB.body.message_id).toMatch(UUID_RE);
    expect(tabB.body.message_id).not.toBe(tabA.body.message_id);
  });

  it("keeps random UUIDs for ordinary messages", async () => {
    const transport = createCopilotTransport({
      sessionId: "sess-1",
      ...makeRefs(),
    });

    const out = await prep(transport)({
      messages: lastMessage("You were just hired."),
    });

    expect(out.body.message_id).toMatch(UUID_RE);
    expect(out.body.expert_kickoff).toBe(false);
  });
});

describe("copilotStreamTransport - folder attachments", () => {
  async function prepare(parts: unknown[]) {
    const transport = createCopilotTransport({
      sessionId: "sess-folders",
      ...makeRefs(),
    });
    return (
      transport as unknown as {
        prepareSendMessagesRequest: (args: { messages: unknown[] }) => Promise<{
          body: { file_ids: string[] | null; folder_ids: string[] | null };
        }>;
      }
    ).prepareSendMessagesRequest({
      messages: [
        { id: "m1", role: "user" as const, parts, metadata: undefined },
      ],
    });
  }

  const FILE_PART = {
    type: "file" as const,
    mediaType: "text/plain",
    filename: "a.txt",
    url: "/api/proxy/api/workspace/files/file-1/download",
  };
  const FOLDER_PART = {
    type: "data-workspace-folder" as const,
    data: { id: "fld-1", name: "Reports", fileCount: 3 },
  };

  it("sends folder ids beside file ids", async () => {
    const { body } = await prepare([
      { type: "text", text: "look" },
      FILE_PART,
      FOLDER_PART,
    ]);
    expect(body.file_ids).toEqual(["file-1"]);
    expect(body.folder_ids).toEqual(["fld-1"]);
  });

  it("sends folder ids with no files at all", async () => {
    const { body } = await prepare([
      { type: "text", text: "look" },
      FOLDER_PART,
    ]);
    expect(body.file_ids).toBeNull();
    expect(body.folder_ids).toEqual(["fld-1"]);
  });

  it("sends null rather than an empty list when nothing is attached", async () => {
    const { body } = await prepare([{ type: "text", text: "hi" }]);
    expect(body.file_ids).toBeNull();
    expect(body.folder_ids).toBeNull();
  });
});
