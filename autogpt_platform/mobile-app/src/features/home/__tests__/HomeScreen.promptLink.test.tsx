import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react-native";

import HomeScreen from "@/app/(app)/index";
import { redirectSystemPath } from "@/app/+native-intent";
import { MARKER_MAX_AGE_MS } from "@/features/promptLink/dictationMarker";
import { releaseHeldPrompt } from "@/features/promptLink/heldPrompt";
import { expertKeys, listExperts, type Expert } from "@/lib/api/experts";
import type { DictationShortcut } from "@/features/chat/useDictation";

import { startChat } from "../startChat";

const mockClearAttachments = jest.fn();
let mockQueryClient: QueryClient | undefined;
let mockParams: { recipient?: string; at?: string } = {};

jest.mock("expo-router", () => ({
  useLocalSearchParams: () => mockParams,
  useNavigation: () => ({ isFocused: () => true, addListener: () => () => {} }),
  router: { navigate: jest.fn(), push: jest.fn() },
}));
jest.mock("@/lib/session", () => ({
  get queryClient() {
    return mockQueryClient ?? { cancelQueries: async () => {}, invalidateQueries: () => {} };
  },
  isSessionGone: () => false,
  signOut: jest.fn(),
}));
jest.mock("@/lib/analytics/client", () => ({
  hasAnalyticsKey: () => false,
  track: jest.fn(),
}));
jest.mock("react-native-keyboard-controller", () => ({
  KeyboardAvoidingView: ({ children }: React.PropsWithChildren) => children,
}));
jest.mock("@/components/ScreenHeader", () => ({
  ScreenHeader: ({ center }: { center: React.ReactNode }) => center,
}));
jest.mock("@/features/home/components/HomeRows", () => ({ HomeRows: () => null }));
jest.mock("@/features/home/components/HomeViewed", () => ({ HomeViewed: () => null }));
jest.mock("@/features/home/components/RecipientPicker", () => {
  const { Text } = jest.requireActual<typeof import("react-native")>("react-native");
  return {
    RecipientPicker: ({ selected }: { selected: { name: string } | null }) => (
      <Text>{`Talking to ${selected?.name ?? "Otto"}`}</Text>
    ),
  };
});
jest.mock("@/features/chat/useAttachments", () => ({
  useAttachments: () => ({
    attachments: [],
    readyFiles: [],
    message: null,
    clear: mockClearAttachments,
    clearSubmitted: jest.fn(),
    replace: jest.fn(),
    attach: jest.fn(),
    remove: jest.fn(),
    retry: jest.fn(),
  }),
}));
// Stands in for the composer: shows the text it starts with, and whether it listens.
jest.mock("@/features/chat/components/Composer", () => {
  const { useEffect, useState } = jest.requireActual<typeof import("react")>("react");
  const { Pressable, Text, TextInput, View } =
    jest.requireActual<typeof import("react-native")>("react-native");
  return {
    Composer: ({
      initialText,
      takeDictationShortcut,
      onSend,
    }: {
      initialText?: string;
      takeDictationShortcut?: () => DictationShortcut | undefined;
      onSend: (text: string) => Promise<boolean>;
    }) => {
      const [text] = useState(initialText ?? "");
      const [listening, setListening] = useState(false);
      useEffect(() => {
        if (takeDictationShortcut?.()) setListening(true);
      }, [takeDictationShortcut]);
      return (
        <View>
          <TextInput accessibilityLabel="Message" value={text} />
          {listening ? <Text>Listening</Text> : null}
          <Pressable accessibilityRole="button" onPress={() => void onSend(text)}>
            <Text>Send</Text>
          </Pressable>
        </View>
      );
    },
  };
});
jest.mock("@/lib/api/chat", () => ({
  ...jest.requireActual("@/lib/api/chat"),
  getSuggestedPrompts: jest.fn(async () => []),
}));
jest.mock("@/lib/api/home", () => ({
  ...jest.requireActual("@/lib/api/home"),
  getHome: jest.fn(() => new Promise(() => {})),
}));
jest.mock("@/lib/api/experts", () => ({
  ...jest.requireActual("@/lib/api/experts"),
  listExperts: jest.fn(),
}));
jest.mock("../startChat", () => ({ startChat: jest.fn(async () => {}) }));
// Stands in for the app's Documents folder, where the Start Dictation action
// leaves its marker.
const mockFiles = new Map<string, string>();
jest.mock("expo-file-system", () => ({
  Paths: { document: "file:///documents" },
  File: function File(dir: string, name: string) {
    const uri = `${dir}/${name}`;
    return {
      get exists() {
        return mockFiles.has(uri);
      },
      textSync: () => mockFiles.get(uri) ?? "",
      delete: () => mockFiles.delete(uri),
    };
  },
}));

function leaveDictationMarker() {
  mockFiles.set("file:///documents/shortcut-dictation.marker", `shortcut-token\n${Date.now()}`);
}

const mina: Expert = {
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

function openLink(url: string) {
  return redirectSystemPath({ path: url, initial: false });
}

async function renderHome(cachedTeam?: Expert[]) {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false, gcTime: Infinity } },
  });
  mockQueryClient = client;
  if (cachedTeam) client.setQueryData(expertKeys.list, cachedTeam, { updatedAt: 1 });
  await render(
    <QueryClientProvider client={client}>
      <HomeScreen />
    </QueryClientProvider>,
  );
}

beforeEach(() => {
  jest.mocked(listExperts).mockResolvedValue([mina]);
});

afterEach(async () => {
  mockQueryClient = undefined;
  mockParams = {};
  releaseHeldPrompt();
  mockFiles.clear();
  jest.clearAllMocks();
  await cleanup();
});

test("a link opened before Home is ready waits, then opens the expert's chat with the text unsent", async () => {
  expect(openLink("autogpt-app://prompt?expert=expert-1&text=Draft%20the%20Q3%20report")).toBe("/");

  await renderHome();

  expect(await screen.findByText("Talking to Mina")).toBeOnTheScreen();
  expect(screen.getByDisplayValue("Draft the Q3 report")).toBeOnTheScreen();
  expect(startChat).not.toHaveBeenCalled();
});

test("a link that arrives while Home is open replaces the recipient and the text", async () => {
  await renderHome();
  expect(await screen.findByText("Talking to Otto")).toBeOnTheScreen();

  await act(async () => {
    openLink("autogpt-app://prompt?expert=expert-1&text=First");
  });
  expect(await screen.findByDisplayValue("First")).toBeOnTheScreen();
  expect(await screen.findByText("Talking to Mina")).toBeOnTheScreen();

  await act(async () => {
    openLink("autogpt-app://prompt?text=Second");
  });
  expect(await screen.findByDisplayValue("Second")).toBeOnTheScreen();
  expect(screen.getByText("Talking to Otto")).toBeOnTheScreen();
  expect(mockClearAttachments).toHaveBeenCalledTimes(2);
  expect(startChat).not.toHaveBeenCalled();
});

test("an expert who is not on the team leaves the text with Otto and says so", async () => {
  jest.mocked(listExperts).mockResolvedValue([]);
  openLink("autogpt-app://prompt?expert=gone-expert&text=Are%20you%20there%3F");

  await renderHome();

  expect(
    await screen.findByText("That expert isn't on your team, so this goes to Otto."),
  ).toBeOnTheScreen();
  expect(screen.getByText("Talking to Otto")).toBeOnTheScreen();
  expect(screen.getByDisplayValue("Are you there?")).toBeOnTheScreen();
});

test("the Start Dictation action opens an empty composer that is listening", async () => {
  leaveDictationMarker();
  openLink("autogpt-app://prompt?expert=expert-1&dictate=1&dictationToken=shortcut-token");

  await renderHome();

  expect(await screen.findByText("Talking to Mina")).toBeOnTheScreen();
  expect(screen.getByLabelText("Message")).toHaveDisplayValue("");
  expect(screen.getByText("Listening")).toBeOnTheScreen();

  await cleanup();
  await renderHome();
  expect(await screen.findByText("Talking to Mina")).toBeOnTheScreen();
  expect(screen.queryByText("Listening")).toBeNull();
});

test("dictate=1 from any other app keeps the text but never starts the microphone", async () => {
  leaveDictationMarker();
  openLink("autogpt-app://prompt?expert=expert-1&text=Hello&dictate=1");

  await renderHome();

  expect(await screen.findByText("Talking to Mina")).toBeOnTheScreen();
  expect(screen.getByDisplayValue("Hello")).toBeOnTheScreen();
  expect(screen.queryByText("Listening")).toBeNull();
});

test("a shortcut that waits too long for Home opens without listening", async () => {
  const now = Date.now();
  const clock = jest.spyOn(Date, "now").mockReturnValue(now);
  try {
    leaveDictationMarker();
    openLink("autogpt-app://prompt?text=Still%20here&dictate=1&dictationToken=shortcut-token");
    clock.mockReturnValue(now + MARKER_MAX_AGE_MS);
    await renderHome();
    expect(screen.getByDisplayValue("Still here")).toBeOnTheScreen();
    expect(screen.queryByText("Listening")).toBeNull();
  } finally {
    clock.mockRestore();
  }
});

test("a long message is cut to 1,000 characters", async () => {
  openLink(`autogpt-app://prompt?text=${"a".repeat(1500)}`);

  await renderHome();

  expect(await screen.findByDisplayValue("a".repeat(1000))).toBeOnTheScreen();
});

test("sending goes to the linked expert, and the link is spent", async () => {
  openLink("autogpt-app://prompt?expert=expert-1&text=Book%20the%20flights");
  await renderHome();
  expect(await screen.findByText("Talking to Mina")).toBeOnTheScreen();

  await fireEvent.press(screen.getByRole("button", { name: "Send" }));
  await waitFor(() => expect(startChat).toHaveBeenCalledWith("Book the flights", "expert-1", []));

  // Home opening again later starts empty, with Otto.
  await cleanup();
  await renderHome();
  expect(await screen.findByText("Talking to Otto")).toBeOnTheScreen();
  expect(screen.queryByDisplayValue("Book the flights")).toBeNull();
});

test("a send that finishes after a new prompt leaves the new draft held", async () => {
  let finish = () => {};
  jest.mocked(startChat).mockReturnValueOnce(new Promise<void>((resolve) => {
    finish = resolve;
  }));
  openLink("autogpt-app://prompt?text=First");
  await renderHome();
  await fireEvent.press(screen.getByRole("button", { name: "Send" }));
  await act(async () => {
    openLink("autogpt-app://prompt?text=Second");
    finish();
  });
  await cleanup();
  await renderHome();
  expect(screen.getByDisplayValue("Second")).toBeOnTheScreen();
});

test("a cancelled roster lookup cannot clear a new link for the same expert", async () => {
  let finishRoster: (experts: Expert[]) => void = () => {};
  jest.mocked(listExperts)
    .mockReturnValueOnce(new Promise(() => {}))
    .mockReturnValueOnce(new Promise((resolve) => {
      finishRoster = resolve;
    }));
  mockParams = { recipient: "expert-1" };
  await renderHome();
  await fireEvent.press(screen.getByRole("button", { name: "Send" }));

  await act(async () => {
    openLink("autogpt-app://prompt?expert=expert-1&text=Second");
  });
  expect(screen.getByDisplayValue("Second")).toBeOnTheScreen();
  await fireEvent.press(screen.getByRole("button", { name: "Send" }));
  expect(startChat).not.toHaveBeenCalled();

  await act(async () => {
    finishRoster([mina]);
  });
  expect(await screen.findByText("Talking to Mina")).toBeOnTheScreen();
  await fireEvent.press(screen.getByRole("button", { name: "Send" }));
  await waitFor(() => expect(startChat).toHaveBeenCalledWith("Second", "expert-1", []));
});

test("a cached linked expert cannot receive a message before the roster refreshes", async () => {
  let finishRoster: (experts: Expert[]) => void = () => {};
  jest.mocked(listExperts).mockReturnValue(new Promise((resolve) => {
    finishRoster = resolve;
  }));
  openLink("autogpt-app://prompt?expert=expert-1&text=Draft");
  await renderHome([mina]);
  expect(screen.getByText("Talking to Mina")).toBeOnTheScreen();
  await fireEvent.press(screen.getByRole("button", { name: "Send" }));
  expect(startChat).not.toHaveBeenCalled();

  await act(async () => {
    finishRoster([]);
  });
  expect(await screen.findByText("That expert isn't on your team, so this goes to Otto.")).toBeOnTheScreen();
  await fireEvent.press(screen.getByRole("button", { name: "Send" }));
  expect(startChat).toHaveBeenCalledWith("Draft", undefined, []);
});

test("opening a new chat clears the previous prompt link", async () => {
  openLink("autogpt-app://prompt?text=Old%20Draft");
  await renderHome();
  expect(screen.getByDisplayValue("Old Draft")).toBeOnTheScreen();

  await act(async () => {
    mockParams = { recipient: "expert-1", at: "1" };
    releaseHeldPrompt();
  });
  expect(screen.getByLabelText("Message")).toHaveDisplayValue("");
});
