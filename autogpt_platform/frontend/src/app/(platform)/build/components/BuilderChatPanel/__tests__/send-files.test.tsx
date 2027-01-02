import type { ChatStatus, UIMessage } from "ai";
import { useState } from "react";
import { afterEach, beforeEach, expect, it, onTestFinished, vi } from "vitest";

import { useReturnedMessagesStore } from "@/app/(platform)/copilot/returnedMessages";
import { act, renderHook, waitFor } from "@/tests/integrations/test-utils";

import { useBuilderChatSend } from "../useBuilderChatSend";

// A file attached in the builder's chat goes out with its message, or comes
// back with a word.

const uploadFileDirect = vi.hoisted(() => vi.fn());
const queueFollowUpMessage = vi.hoisted(() => vi.fn());
const toast = vi.hoisted(() => vi.fn());

vi.mock("@/lib/direct-upload", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/lib/direct-upload")>()),
  uploadFileDirect,
}));
vi.mock("@/app/(platform)/copilot/helpers/queueFollowUpMessage", () => ({
  queueFollowUpMessage,
}));
vi.mock("@/components/molecules/Toast/use-toast", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("@/components/molecules/Toast/use-toast")
  >()),
  toast,
}));

const SCOPE = { organizationId: "org-acme", teamId: "team-design" };
const PRICES = new File(["x"], "prices.pdf", { type: "application/pdf" });
const UPLOADED = {
  file_id: "file-1",
  name: "prices.pdf",
  mime_type: "application/pdf",
};
const WORKSPACE_FILE = {
  kind: "workspace" as const,
  fileId: "file-2",
  name: "notes.txt",
  mimeType: "text/plain",
};

interface StreamState {
  sessionId: string | null;
  status: ChatStatus;
  isFinishProbing: boolean;
  heldKey?: string | null;
}

const sendMessage = vi.fn();

function returnedText() {
  const [returned] = Object.values(
    useReturnedMessagesStore.getState().messages,
  ).flat();
  return returned?.text ?? null;
}

function renderChat(initial: Partial<StreamState> = {}) {
  let stream: StreamState = {
    sessionId: "session-1",
    status: "ready",
    isFinishProbing: false,
    ...initial,
  };
  const view = renderHook(
    (props: StreamState) => {
      const [messages, setMessages] = useState<UIMessage[]>([]);
      return useBuilderChatSend({
        ...props,
        isReconnecting: false,
        tenantScope: SCOPE,
        messages,
        setMessages,
        sendMessage,
      });
    },
    { initialProps: stream },
  );
  return {
    chat: () => view.result.current,
    update(next: Partial<StreamState>) {
      stream = { ...stream, ...next };
      view.rerender(stream);
    },
    unmount: view.unmount,
    send(
      ...message: Parameters<ReturnType<typeof useBuilderChatSend>["onSend"]>
    ) {
      let sent!: Promise<void>;
      act(() => {
        sent = view.result.current.onSend(...message);
      });
      return sent;
    },
  };
}

beforeEach(() => {
  uploadFileDirect.mockResolvedValue(UPLOADED);
  useReturnedMessagesStore.setState({ messages: {} });
});

afterEach(() => {
  vi.clearAllMocks();
  sendMessage.mockReset();
  window.sessionStorage.clear();
});

it("uploads the file where the workflow is, and sends it with the message", async () => {
  const view = renderChat();
  const sent = view.send("Use these prices", [PRICES]);

  await waitFor(() =>
    expect(view.chat().pendingSend).toMatchObject({
      text: "Use these prices",
      attachments: [{ name: "prices.pdf", isUploading: true }],
    }),
  );
  await act(() => sent);

  expect(uploadFileDirect).toHaveBeenCalledWith(PRICES, "session-1", SCOPE);
  expect(sendMessage).toHaveBeenCalledTimes(1);
  expect(sendMessage.mock.calls[0][0]).toMatchObject({
    text: "Use these prices",
    files: [{ type: "file", filename: "prices.pdf" }],
  });
  expect(view.chat().pendingSend).toBeNull();
});

it.each([
  ["a file without a word", "", [PRICES], [], "prices.pdf"],
  ["a file of the workspace", "Read it", [], [WORKSPACE_FILE], "notes.txt"],
])("sends %s", async (_, text, files, workspaceFiles, filename) => {
  const view = renderChat();
  await act(() => view.send(text, files, workspaceFiles));

  expect(sendMessage.mock.calls[0][0]).toMatchObject({ files: [{ filename }] });
});

it("waits until the last answer has settled", async () => {
  const view = renderChat({ isFinishProbing: true });
  const sent = view.send("Use these prices", [PRICES]);
  await waitFor(() => expect(uploadFileDirect).toHaveBeenCalled());
  await act(() => new Promise((resolve) => setTimeout(resolve, 0)));
  expect(view.chat().pendingSend).not.toBeNull();
  expect(sendMessage).not.toHaveBeenCalled();

  view.update({ isFinishProbing: false });
  await act(() => sent);
  expect(sendMessage).toHaveBeenCalledTimes(1);
});

it("lets a follow-up that starts first have its turn", async () => {
  // The server's turn has ended, so the follow-up is held for the next one.
  queueFollowUpMessage.mockRejectedValueOnce(
    Object.assign(new Error("no turn"), {
      name: "QueueFollowUpNotActiveError",
    }),
  );
  let turn = 0;
  const sentIn: [number, string][] = [];
  sendMessage.mockImplementation(({ text }) => sentIn.push([turn, text]));
  const view = renderChat({ status: "streaming" });
  const sent = view.send("Use these prices", [PRICES]);
  await waitFor(() => expect(uploadFileDirect).toHaveResolved());
  await act(() => view.send("And be quick"));

  view.update({ status: "ready" });
  await waitFor(() => expect(sentIn).toEqual([[0, "And be quick"]]));
  expect(view.chat().pendingSend).toMatchObject({ text: "Use these prices" });

  turn = 1;
  view.update({ status: "streaming" });
  view.update({ status: "ready" });
  await act(() => sent);
  expect(sentIn).toEqual([
    [0, "And be quick"],
    [1, "Use these prices"],
  ]);
  expect(view.chat().pendingSend).toBeNull();
});

it("fails aloud when nothing could be uploaded, for the composer to put it back", async () => {
  silenceUploadError();
  uploadFileDirect.mockRejectedValue(new Error("offline"));
  const view = renderChat();

  await act(() => expect(view.send("Prices", [PRICES])).rejects.toThrow());
  expect(sendMessage).not.toHaveBeenCalled();
});

interface Upload {
  promise: Promise<typeof UPLOADED>;
  end: () => void;
}

const UPLOADS: [string, () => Upload][] = [
  [
    "worked",
    () => {
      const { promise, resolve } = Promise.withResolvers<typeof UPLOADED>();
      return { promise, end: () => resolve(UPLOADED) };
    },
  ],
  [
    "failed",
    () => {
      silenceUploadError();
      const { promise, reject } = Promise.withResolvers<typeof UPLOADED>();
      return { promise, end: () => reject(new Error("offline")) };
    },
  ],
];

it.each(UPLOADS)(
  "sends nothing into another workflow's chat, keeps the words and says so, whether the upload %s",
  async (_, startUpload) => {
    const upload = startUpload();
    uploadFileDirect.mockReturnValue(upload.promise);
    const view = renderChat();
    const sent = view.send("Use these prices", [PRICES]);

    view.update({ sessionId: "session-2" });
    upload.end();
    await act(() => sent);

    expect(sendMessage).not.toHaveBeenCalled();
    expect(returnedText()).toBeNull();
    expect(toast).toHaveBeenCalledWith({
      title: "Message not sent",
      description:
        "You opened another workflow before it went out. Its text will be back in its chat's composer; attach the files again.",
    });

    view.update({ sessionId: "session-1" });
    await waitFor(() => expect(returnedText()).toBe("Use these prices"));
  },
);

it.each(UPLOADS)(
  "keeps the words when the builder was left while the file uploaded, whether that %s",
  async (_, startUpload) => {
    const upload = startUpload();
    uploadFileDirect.mockReturnValue(upload.promise);
    const left = renderChat();
    const sent = left.send("Use these prices", [PRICES]);

    left.unmount();
    upload.end();
    await act(() => sent);
    expect(sendMessage).not.toHaveBeenCalled();

    renderChat();
    await waitFor(() => expect(returnedText()).toBe("Use these prices"));
  },
);

it("says once that the words are back, when their chat is open again by then", async () => {
  const upload = Promise.withResolvers<typeof UPLOADED>();
  uploadFileDirect.mockReturnValue(upload.promise);
  const left = renderChat();
  const sent = left.send("Use these prices", [PRICES]);

  left.unmount();
  renderChat();
  upload.resolve(UPLOADED);
  await act(() => sent);

  expect(sendMessage).not.toHaveBeenCalled();
  expect(returnedText()).toBe("Use these prices");
  expect(toast.mock.calls).toEqual([
    [
      {
        title: "Message not sent",
        description:
          "You opened another workflow before it went out. Its text is back in the composer; attach the files again.",
      },
    ],
  ]);
});

it("promises nothing where nothing is kept", async () => {
  const upload = Promise.withResolvers<typeof UPLOADED>();
  uploadFileDirect.mockReturnValue(upload.promise);
  const left = renderChat({ heldKey: null });
  const sent = left.send("Use these prices", [PRICES]);

  left.unmount();
  upload.resolve(UPLOADED);
  await act(() => sent);

  expect(toast).toHaveBeenCalledWith({
    title: "Message not sent",
    description:
      "You opened another workflow before it went out. Its text wasn't kept; write it again and attach the files.",
  });
  expect(JSON.stringify(window.sessionStorage)).not.toContain(
    "Use these prices",
  );
});

// The upload's failure is logged as well as shown.
function silenceUploadError() {
  const log = vi.spyOn(console, "error").mockImplementation(() => undefined);
  onTestFinished(() => log.mockRestore());
}
