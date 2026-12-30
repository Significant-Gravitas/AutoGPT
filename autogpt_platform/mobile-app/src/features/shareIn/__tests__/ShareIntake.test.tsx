import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react-native";
import type { ShareIntent } from "expo-share-intent";

import { MAX_ATTACHMENT_BYTES } from "@/features/chat/attachmentHelpers";
import { openHome } from "@/features/home/openHome";
import { startChat } from "@/features/home/startChat";
import { expertKeys, type Expert } from "@/lib/api/experts";

import { shareIntentOptions } from "../shareIntent";
import { ShareIntake } from "../ShareIntake";
import { discardSharedCopies } from "../sharedCopies";
import { uploadShared, type UploadResult } from "../uploadShared";

let mockModule: object | null = {};
let mockShare: { hasShareIntent: boolean; shareIntent: ShareIntent };
const mockReset = jest.fn();

jest.mock("expo-share-intent", () => ({
  get ShareIntentModule() {
    return mockModule;
  },
  useShareIntentContext: () => ({ ...mockShare, resetShareIntent: mockReset }),
}));
jest.mock("react-native-safe-area-context", () =>
  jest.requireActual("react-native-safe-area-context/jest/mock").default,
);
jest.mock("react-native-keyboard-controller", () =>
  jest.requireActual("react-native-keyboard-controller/jest"),
);
jest.mock("react-native-reanimated", () => {
  const { View } = jest.requireActual<typeof import("react-native")>("react-native");
  const transition = { duration: () => undefined };
  return { __esModule: true, default: { View }, FadeInDown: transition, FadeOutDown: transition };
});
jest.mock("@/components/ExpertAvatar", () => ({ ExpertAvatar: () => null }));
jest.mock("@/features/home/startChat", () => ({ startChat: jest.fn(async () => undefined) }));
jest.mock("@/features/home/openHome", () => ({ openHome: jest.fn() }));
jest.mock("../uploadShared", () => ({ uploadShared: jest.fn() }));
jest.mock("../sharedCopies", () => ({
  discardSharedCopies: jest.fn(),
  shareCopyFolders: () => ["file:///group/"],
}));

const expert: Expert = {
  id: "expert-1",
  name: "Mina",
  role: "Finance",
  job_title: null,
  avatar_url: null,
  tagline: null,
  categories: ["finance"],
  last_run_at: null,
  last_run_status: null,
  schedules_paused_at: null,
  setup_status: "ready",
  source_template_id: null,
};

const LINK: ShareIntent = {
  type: "weburl",
  text: "https://example.com/post",
  webUrl: "https://example.com/post",
  files: null,
};

const PDF: ShareIntent = {
  type: "file",
  text: null,
  webUrl: null,
  files: [
    {
      path: "file:///group/report.pdf",
      fileName: "report.pdf",
      mimeType: "application/pdf",
      size: 1000,
      width: null,
      height: null,
      duration: null,
    },
  ],
};

async function openShare(shareIntent: ShareIntent, canOpen = true) {
  mockShare = { hasShareIntent: true, shareIntent };
  const client = new QueryClient({
    defaultOptions: { queries: { staleTime: Infinity, gcTime: Infinity } },
  });
  client.setQueryData(expertKeys.list, [expert]);
  function tree(isOpen: boolean) {
    return (
      <QueryClientProvider client={client}>
        <ShareIntake canOpen={isOpen} />
      </QueryClientProvider>
    );
  }
  const view = await render(tree(canOpen));
  return async (next: ShareIntent | null, isOpen = true) => {
    mockShare = { hasShareIntent: next !== null, shareIntent: next ?? LINK };
    await view.rerender(tree(isOpen));
  };
}

async function press(name: string) {
  await fireEvent.press(screen.getByRole("button", { name }));
}

beforeEach(() => {
  mockModule = {};
  mockShare = { hasShareIntent: false, shareIntent: LINK };
});

afterEach(async () => {
  await cleanup();
  jest.clearAllMocks();
});

it("turns sharing off where the app has no share module, as in Expo Go", () => {
  expect(shareIntentOptions().disabled).toBe(false);
  mockModule = null;
  expect(shareIntentOptions().disabled).toBe(true);
});

it("shows nothing until something is shared", async () => {
  await render(<ShareIntake canOpen />);
  expect(screen.queryByText("Send to")).toBeNull();
});

it("sends a link with a note to Otto", async () => {
  await openShare(LINK);
  expect(screen.getByText("https://example.com/post")).toBeTruthy();
  expect(screen.getByRole("radio", { name: "Otto" }).props.accessibilityState.selected).toBe(
    true,
  );

  await fireEvent.changeText(screen.getByLabelText("Note"), "Sum this up");
  await press("Send");

  expect(startChat).toHaveBeenCalledWith(
    "Sum this up\n\nhttps://example.com/post",
    undefined,
    [],
  );
  expect(mockReset).toHaveBeenCalled();
});

it("uploads a file and sends it to the expert picked", async () => {
  jest.mocked(uploadShared).mockResolvedValue({
    ok: true,
    file: { id: "file-1", name: "report.pdf", isImage: false },
  });
  await openShare(PDF);
  expect(screen.getByText("report.pdf")).toBeTruthy();

  await fireEvent.press(screen.getByRole("radio", { name: "Mina" }));
  await press("Send");

  expect(uploadShared).toHaveBeenCalledWith(
    expect.objectContaining({ uri: "file:///group/report.pdf", name: "report.pdf" }),
    expect.any(Function),
  );
  expect(startChat).toHaveBeenCalledWith("", "expert-1", [
    { id: "file-1", name: "report.pdf" },
  ]);
  expect(discardSharedCopies).toHaveBeenCalled();
  expect(mockReset).toHaveBeenCalled();
});

it("offers to finish in the app when a file can't be sent", async () => {
  jest.mocked(uploadShared).mockResolvedValue({
    ok: false,
    error: "That file is too large to attach.",
  });
  await openShare(PDF);
  expect(screen.queryByRole("button", { name: "Open in AutoGPT" })).toBeNull();

  await fireEvent.changeText(screen.getByLabelText("Note"), "Check this");
  await press("Send");

  expect(screen.getByText("That file is too large to attach.")).toBeTruthy();
  expect(startChat).not.toHaveBeenCalled();
  expect(mockReset).not.toHaveBeenCalled();

  await press("Open in AutoGPT");

  expect(openHome).toHaveBeenCalledWith(null, { text: "Check this", files: [] });
  expect(mockReset).toHaveBeenCalled();
});

it("keeps the note when a file is too large to upload", async () => {
  await openShare({
    ...PDF,
    files: PDF.files?.map((file) => ({ ...file, size: MAX_ATTACHMENT_BYTES + 1 })) ?? [],
  });
  expect(screen.getByText("That file is too large to attach.")).toBeTruthy();
  await fireEvent.changeText(screen.getByLabelText("Note"), "Check this");
  await press("Open in AutoGPT");
  expect(openHome).toHaveBeenCalledWith(null, { text: "Check this", files: [] });
  expect(uploadShared).not.toHaveBeenCalled();
});

it("keeps a new share open when the earlier upload finishes", async () => {
  let complete: (result: UploadResult) => void = () => {};
  jest.mocked(uploadShared).mockReturnValueOnce(
    new Promise((resolve) => {
      complete = resolve;
    }),
  );
  const replaceShare = await openShare(PDF);
  await press("Send");
  await replaceShare(LINK);
  await fireEvent.changeText(screen.getByLabelText("Note"), "Keep this");
  await act(async () => {
    complete({ ok: true, file: { id: "file-1", name: "report.pdf", isImage: false } });
  });
  expect(screen.getByDisplayValue("Keep this")).toBeTruthy();
  expect(screen.getByText("The previous share didn't send. Share it again to retry.")).toBeTruthy();
  expect(startChat).not.toHaveBeenCalled();
  expect(mockReset).not.toHaveBeenCalled();
  expect(discardSharedCopies).toHaveBeenCalledWith([
    expect.objectContaining({ uri: "file:///group/report.pdf" }),
  ]);
});

it("uploads a new delivery even when its attachment URI matches a failed send", async () => {
  jest.mocked(uploadShared)
    .mockResolvedValueOnce({ ok: true, file: { id: "first", name: "report.pdf", isImage: false } })
    .mockResolvedValueOnce({ ok: true, file: { id: "second", name: "report.pdf", isImage: false } });
  jest.mocked(startChat).mockRejectedValueOnce(new Error("offline"));
  const replaceShare = await openShare(PDF);
  await press("Send");
  await replaceShare({ ...PDF });
  await press("Send");
  expect(uploadShared).toHaveBeenCalledTimes(2);
  expect(startChat).toHaveBeenLastCalledWith("", undefined, [
    { id: "second", name: "report.pdf" },
  ]);
});

it("warns about an interrupted send after the replacement share has closed", async () => {
  let complete: (result: UploadResult) => void = () => {};
  jest.mocked(uploadShared).mockReturnValueOnce(new Promise((resolve) => {
    complete = resolve;
  }));
  const replaceShare = await openShare(PDF);
  await press("Send");
  await replaceShare(LINK);
  await press("Close");
  await replaceShare(null);

  await act(async () => {
    complete({ ok: true, file: { id: "file-1", name: "report.pdf", isImage: false } });
  });

  expect(screen.getByText("The previous share didn't send. Share it again to retry.")).toBeTruthy();
  await press("Dismiss");
  expect(screen.queryByText("The previous share didn't send. Share it again to retry.")).toBeNull();
});

it("retires replaced copies even when sign-in still blocks the sheet", async () => {
  const replaceShare = await openShare(PDF, false);
  expect(screen.queryByText("Send to")).toBeNull();
  await replaceShare(LINK, false);
  expect(discardSharedCopies).toHaveBeenCalledWith([
    expect.objectContaining({ uri: "file:///group/report.pdf" }),
  ]);
  expect(mockReset).not.toHaveBeenCalled();
  await replaceShare(LINK, true);
  expect(screen.getByText("https://example.com/post")).toBeTruthy();
});

it("keeps a file that uploaded when the chat couldn't start, and sends it on the retry", async () => {
  jest.mocked(uploadShared).mockResolvedValue({
    ok: true,
    file: { id: "file-1", name: "report.pdf", isImage: false },
  });
  jest.mocked(startChat).mockRejectedValueOnce(new Error("offline"));
  await openShare(PDF);

  await press("Send");
  expect(screen.getByText("Couldn't send it. Try again.")).toBeTruthy();

  await press("Send");
  expect(uploadShared).toHaveBeenCalledTimes(1);
  expect(startChat).toHaveBeenLastCalledWith("", undefined, [
    { id: "file-1", name: "report.pdf" },
  ]);
  expect(mockReset).toHaveBeenCalled();
});

it("can't send a share with nothing in it", async () => {
  await openShare({ type: "file", text: null, webUrl: null, files: [] });
  expect(screen.getByText("There's nothing here AutoGPT can send.")).toBeTruthy();
  await press("Send");
  expect(startChat).not.toHaveBeenCalled();
});
