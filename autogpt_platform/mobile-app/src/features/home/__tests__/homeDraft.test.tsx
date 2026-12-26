import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react-native";

import HomeScreen from "@/app/(app)/index";
import { MAX_ATTACHMENT_BYTES } from "@/features/chat/attachmentHelpers";
import { pickFrom } from "@/features/chat/pickFiles";
import { holdPrompt, releaseHeldPrompt } from "@/features/promptLink/heldPrompt";
import { chatKeys } from "@/lib/api/chat";
import { expertKeys } from "@/lib/api/experts";
import { homeKeys } from "@/lib/api/home";

import { clearHomeDraft, setHomeDraft } from "../homeDraft";
import { startChat } from "../startChat";

let mockParams: { recipient?: string; at?: string } = {};

jest.mock("expo-router", () => ({
  useLocalSearchParams: () => mockParams,
  useNavigation: () => ({ isFocused: () => true, addListener: () => () => {} }),
  router: { navigate: jest.fn(), push: jest.fn() },
}));
jest.mock("react-native-safe-area-context", () =>
  jest.requireActual("react-native-safe-area-context/jest/mock").default,
);
jest.mock("react-native-keyboard-controller", () =>
  jest.requireActual("react-native-keyboard-controller/jest"),
);
jest.mock("@/components/ScreenHeader", () => ({ ScreenHeader: () => null }));
jest.mock("@/features/home/components/HomeRows", () => ({ HomeRows: () => null }));
jest.mock("@/features/home/components/HomeViewed", () => ({ HomeViewed: () => null }));
jest.mock("@/features/settings/components/UsageDataSheet", () => ({
  UsageDataSheet: () => null,
}));
jest.mock("@/features/chat/pickFiles", () => ({
  chooseAttachSource: jest.fn(async () => "files"),
  pickFrom: jest.fn(),
}));
jest.mock("../startChat", () => ({ startChat: jest.fn(async () => {}) }));
jest.mock("@/lib/analytics/client", () => ({
  hasAnalyticsKey: () => false,
  track: jest.fn(),
}));
// Stands in for the composer: shows the text it starts with and its files.
jest.mock("@/features/chat/components/Composer", () => {
  const { useState } = jest.requireActual<typeof import("react")>("react");
  const { Pressable, Text, View } = jest.requireActual<typeof import("react-native")>("react-native");
  return {
    Composer: ({
      initialText,
      attachments = [],
      onAttach,
      onSend,
    }: {
      initialText?: string;
      attachments?: { name: string; status: string }[];
      onAttach: () => void;
      onSend: (text: string) => void;
    }) => {
      const [text] = useState(initialText ?? "");
      return (
        <View>
          <Text>{`Composer: ${text}`}</Text>
          <Pressable accessibilityRole="button" onPress={onAttach}><Text>Attach</Text></Pressable>
          <Pressable accessibilityRole="button" onPress={() => onSend(text)}><Text>Send</Text></Pressable>
          {attachments.map((item) => (
            <Text key={item.name}>{`${item.name} (${item.status})`}</Text>
          ))}
        </View>
      );
    },
  };
});

function newClient() {
  const client = new QueryClient({
    defaultOptions: { queries: { staleTime: Infinity, gcTime: Infinity } },
  });
  client.setQueryData(chatKeys.suggestedPrompts, []);
  client.setQueryData(homeKeys.dashboard, null);
  client.setQueryData(expertKeys.list, []);
  return client;
}

function homeTree(client: QueryClient) {
  return (
    <QueryClientProvider client={client}>
      <HomeScreen />
    </QueryClientProvider>
  );
}

async function openHome() {
  await render(homeTree(newClient()));
}

afterEach(async () => {
  await cleanup();
  clearHomeDraft();
  releaseHeldPrompt();
  mockParams = {};
});

it("puts a share's message and uploaded files in the composer", async () => {
  setHomeDraft("42", {
    text: "Check this\n\nhttps://example.com",
    files: [{ id: "file-1", name: "report.pdf", isImage: false }],
  });
  mockParams = { recipient: "otto", at: "42" };

  await openHome();

  expect(screen.getByText("Composer: Check this\n\nhttps://example.com")).toBeTruthy();
  expect(screen.getByText("report.pdf (ready)")).toBeTruthy();
});

it("opens empty when the request carries no draft", async () => {
  setHomeDraft("41", { text: "Old", files: [] });
  mockParams = { recipient: "otto", at: "42" };

  await openHome();

  expect(screen.getByText("Composer: ")).toBeTruthy();
});

it("takes a draft that arrives while Home is already open", async () => {
  setHomeDraft("42", {
    text: "Old",
    files: [{ id: "file-1", name: "report.pdf", isImage: false }],
  });
  mockParams = { recipient: "otto", at: "42" };
  const client = newClient();
  const view = await render(homeTree(client));
  expect(screen.getByText("report.pdf (ready)")).toBeTruthy();

  setHomeDraft("43", {
    text: "Look at this",
    files: [{ id: "file-2", name: "photo.jpg", isImage: true }],
  });
  mockParams = { recipient: "otto", at: "43" };
  await view.rerender(homeTree(client));

  expect(screen.getByText("Composer: Look at this")).toBeTruthy();
  expect(screen.getByText("photo.jpg (ready)")).toBeTruthy();
  expect(screen.queryByText("report.pdf (ready)")).toBeNull();
});

it("clears the submitted draft's attachment warning after sending", async () => {
  jest.mocked(pickFrom).mockResolvedValueOnce([{
    name: "large.pdf",
    uri: "file:///cache/large.pdf",
    mimeType: "application/pdf",
    size: MAX_ATTACHMENT_BYTES + 1,
    isImage: false,
  }]);
  setHomeDraft("44", { text: "Check this", files: [] });
  mockParams = { recipient: "otto", at: "44" };
  await openHome();

  await fireEvent.press(screen.getByRole("button", { name: "Attach" }));
  expect(screen.getByText("That file is too large to attach.")).toBeTruthy();
  await fireEvent.press(screen.getByRole("button", { name: "Send" }));

  expect(startChat).toHaveBeenCalledWith("Check this", undefined, []);
  expect(screen.queryByText("That file is too large to attach.")).toBeNull();
});

it("opens a new chat without text or files from the previous share", async () => {
  setHomeDraft("45", {
    text: "Private report",
    files: [{ id: "file-3", name: "private.pdf", isImage: false }],
  });
  mockParams = { recipient: "first-expert", at: "45" };
  const client = newClient();
  const view = await render(homeTree(client));
  expect(screen.getByText("Composer: Private report")).toBeTruthy();
  expect(screen.getByText("private.pdf (ready)")).toBeTruthy();

  mockParams = { recipient: "second-expert", at: "46" };
  await view.rerender(homeTree(client));

  expect(screen.getByText("Composer: ")).toBeTruthy();
  expect(screen.queryByText("private.pdf (ready)")).toBeNull();
});

it("lets a prompt link replace a share's draft", async () => {
  setHomeDraft("47", {
    text: "Shared report",
    files: [{ id: "file-4", name: "shared.pdf", isImage: false }],
  });
  mockParams = { recipient: "otto", at: "47" };
  await openHome();
  expect(screen.getByText("shared.pdf (ready)")).toBeTruthy();

  await act(async () => {
    holdPrompt({ expertID: null, text: "From Siri" });
  });

  expect(screen.getByText("Composer: From Siri")).toBeTruthy();
  expect(screen.queryByText("shared.pdf (ready)")).toBeNull();
});
