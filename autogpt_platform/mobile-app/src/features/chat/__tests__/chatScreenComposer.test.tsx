import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, fireEvent, render, screen } from "@testing-library/react-native";

import ChatScreen from "@/app/(app)/chat/[sessionId]";
import { clearAllDrafts } from "@/features/chat/drafts";
import { chatKeys, emptySession } from "@/lib/api/chat";
import { expertKeys, listExperts, type Expert } from "@/lib/api/experts";

const SESSION_ID = "00000000-0000-4000-8000-000000000001";
const OTHER_SESSION_ID = "00000000-0000-4000-8000-000000000002";
let mockSessionID = SESSION_ID;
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

jest.mock("expo-router", () => ({
  useLocalSearchParams: () => ({ sessionId: mockSessionID }),
  useFocusEffect: jest.fn(),
}));
jest.mock("react-native-drawer-layout", () => ({
  Drawer: ({
    children,
    renderDrawerContent,
  }: React.PropsWithChildren<{ renderDrawerContent: () => React.ReactNode }>) => (
    <>
      {children}
      {renderDrawerContent()}
    </>
  ),
}));
jest.mock("react-native-keyboard-controller", () => ({
  KeyboardStickyView: ({ children }: React.PropsWithChildren) => children,
}));
jest.mock("react-native-safe-area-context", () => ({
  useSafeAreaInsets: () => ({ top: 0, bottom: 0 }),
}));
jest.mock("@/components/PageFrame", () => ({
  PageFrame: ({ children }: React.PropsWithChildren) => children,
}));
jest.mock("@/components/FloatingHeader", () => ({
  FLOATING_HEADER_HEIGHT: 40,
  FloatingHeader: () => null,
}));
jest.mock("@/components/IconButton", () => ({ IconButton: () => null }));
jest.mock("@/components/Toast", () => ({ Toast: () => null }));
jest.mock("@/features/chat/components/ChatIdentity", () => ({ ChatIdentity: () => null }));
jest.mock("@/features/expertPanel/components/OttoPanel", () => ({ OttoPanel: () => null }));
// Stands in for the panel's "Add routine", which hands the composer its text.
jest.mock("@/features/expertPanel/components/ExpertPanel", () => {
  const { Pressable, Text } = jest.requireActual<typeof import("react-native")>("react-native");
  return {
    ExpertPanel: ({ onCompose }: { onCompose: (text: string) => void }) => (
      <Pressable accessibilityRole="button" onPress={() => onCompose("Set up a routine to ")}>
        <Text>Add routine</Text>
      </Pressable>
    ),
  };
});
jest.mock("@/features/chat/components/MessageList", () => ({ MessageList: () => null }));
jest.mock("@/features/chat/components/ApprovalQueue/ApprovalQueue", () => ({
  ApprovalQueue: () => null,
}));
jest.mock("@/features/chat/components/ScrollToEndButton", () => ({ ScrollToEndButton: () => null }));
jest.mock("@/features/chat/useChatThread", () => ({
  useChatThread: () => ({ messages: [], send: () => true }),
}));
jest.mock("@/features/chat/useAttachments", () => ({ useAttachments: () => ({ clear: () => {} }) }));
jest.mock("@/features/chat/useMessageList", () => ({
  useMessageList: () => ({ anchorNextTurn: () => {} }),
}));
// The phone's key-value store, where the panel's text waits as the chat's draft.
const mockStored = new Map<string, string>();
jest.mock("expo-sqlite/kv-store", () => ({
  __esModule: true,
  default: {
    getItemSync: (key: string) => mockStored.get(key) ?? null,
    setItemSync: (key: string, value: string) => mockStored.set(key, value),
    removeItemSync: (key: string) => mockStored.delete(key),
  },
}));
// Starts from the chat's draft and, like the real one, clears it once a send is accepted.
jest.mock("@/features/chat/components/Composer", () => {
  const { Pressable, Text, TextInput, View } =
    jest.requireActual<typeof import("react-native")>("react-native");
  const { readDraft, saveDraft } =
    jest.requireActual<typeof import("@/features/chat/drafts")>("@/features/chat/drafts");
  return {
    Composer: ({
      placeholder,
      draftID,
      onSend,
    }: {
      placeholder: string;
      draftID?: string;
      onSend: (text: string) => boolean;
    }) => {
      const text = draftID ? readDraft(draftID) : "";
      function handleSend() {
        if (onSend(text) && draftID) saveDraft(draftID, "");
      }
      return (
        <View>
          <TextInput placeholder={placeholder} value={text} />
          <Pressable accessibilityRole="button" onPress={handleSend}>
            <Text>Send</Text>
          </Pressable>
        </View>
      );
    },
  };
});
jest.mock("@/features/push/pushSetup", () => ({
  setForegroundPathname: jest.fn(),
}));
jest.mock("@/features/push/PushPrimer", () => ({ PushPrimer: () => null }));
jest.mock("@/features/push/usePushPrimer", () => ({
  usePushPrimer: () => ({ isVisible: false, offer: jest.fn(), close: jest.fn() }),
}));
jest.mock("@/lib/api/experts", () => ({
  ...jest.requireActual("@/lib/api/experts"),
  listExperts: jest.fn(),
}));

// Also stops a save still waiting, so none lands after the test.
afterEach(() => clearAllDrafts());

function openChat(expertID?: string, experts?: Expert[]) {
  mockSessionID = SESSION_ID;
  const client = new QueryClient({
    defaultOptions: { queries: { staleTime: Infinity, gcTime: Infinity } },
  });
  for (const id of [SESSION_ID, OTHER_SESSION_ID]) {
    client.setQueryData(chatKeys.session(id), emptySession(id, expertID));
  }
  if (experts) client.setQueryData(expertKeys.list, experts);
  function tree() {
    return (
      <QueryClientProvider client={client}>
        <ChatScreen />
      </QueryClientProvider>
    );
  }
  const rendered = render(tree());
  return { client, rendered, tree };
}

test("an ordinary chat shows Otto in the composer", async () => {
  const { rendered } = openChat();
  await rendered;
  expect(screen.getByPlaceholderText("Ask Otto anything")).toBeOnTheScreen();
});

test("an expert chat uses the fallback until the name loads", async () => {
  jest.mocked(listExperts).mockImplementation(() => new Promise(() => {}));
  const { client, rendered } = openChat(expert.id);
  await rendered;
  expect(screen.getByPlaceholderText("Ask anything")).toBeOnTheScreen();

  await act(() => client.setQueryData(expertKeys.list, [expert]));
  expect(await screen.findByPlaceholderText("Ask Mina anything")).toBeOnTheScreen();
});

test("an expert chat keeps the fallback if the expert is missing", async () => {
  const { rendered } = openChat(expert.id, []);
  await rendered;
  expect(screen.getByPlaceholderText("Ask anything")).toBeOnTheScreen();
});

test("the panel's Add routine starts the composer with the request", async () => {
  const { rendered } = openChat(expert.id, [expert]);
  await rendered;

  await fireEvent.press(screen.getByRole("button", { name: "Add routine" }));

  expect(await screen.findByDisplayValue("Set up a routine to ")).toBeOnTheScreen();
});

test("the request stays with its chat and is spent once sent", async () => {
  const { rendered, tree } = openChat(expert.id, [expert]);
  const { rerender } = await rendered;

  await fireEvent.press(screen.getByRole("button", { name: "Add routine" }));
  expect(await screen.findByDisplayValue("Set up a routine to ")).toBeOnTheScreen();

  mockSessionID = OTHER_SESSION_ID;
  await rerender(tree());
  expect(screen.queryByDisplayValue("Set up a routine to ")).toBeNull();

  mockSessionID = SESSION_ID;
  await rerender(tree());
  expect(await screen.findByDisplayValue("Set up a routine to ")).toBeOnTheScreen();
  await fireEvent.press(screen.getByRole("button", { name: "Send" }));

  mockSessionID = OTHER_SESSION_ID;
  await rerender(tree());
  mockSessionID = SESSION_ID;
  await rerender(tree());
  expect(screen.queryByDisplayValue("Set up a routine to ")).toBeNull();
});
