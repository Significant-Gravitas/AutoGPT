import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, fireEvent, render, screen } from "@testing-library/react-native";
import type { UIMessage } from "ai";
import "react-native-gesture-handler/jestSetup";
import { GestureHandlerRootView } from "react-native-gesture-handler";

import { track } from "@/lib/analytics/client";
import { fileDownloadURL } from "@/lib/api/workspace";

import { MessageBubble } from "../components/MessageBubble";

jest.mock("@/lib/auth/token", () => ({
  assertSameSession: jest.fn(),
  clearAccessToken: jest.fn(),
  getAccessToken: jest.fn(async () => "test-token"),
  sessionMark: jest.fn(() => "session-1"),
}));
jest.mock("@/lib/analytics/client", () => ({ track: jest.fn() }));
jest.mock("react-native-safe-area-context", () =>
  jest.requireActual("react-native-safe-area-context/jest/mock").default,
);
jest.mock("@/components/Icon", () => ({ Icon: () => null }));
// A plain view that keeps the props it was given, so a test can read the source.
jest.mock("expo-image", () => {
  const { View } = jest.requireActual("react-native");
  return { Image: (props: object) => <View testID="expo-image" {...props} /> };
});
// The live screen loads native modules jest has none of; these cards aren't under test.
jest.mock("../components/DesktopCard/DesktopCard", () => ({ DesktopCard: () => null }));
jest.mock("../components/NoticeCard/NoticeCard", () => ({ NoticeCard: () => null }));
jest.mock("../components/SetupCard/SetupCard", () => ({ SetupCard: () => null }));
// The markdown parser ships ESM only, which jest can't load; markdown images
// are covered through ChatImage in ChatImage.test.tsx.
jest.mock("../components/Markdown", () => {
  const { Text } = jest.requireActual("react-native");
  return { Markdown: ({ text }: { text: string }) => <Text>{text}</Text> };
});

const FILE_ID = "0f8fad5b-d9cb-469f-a165-70867728950e";

function renderUIPart(output: unknown, state = "output-available") {
  return {
    type: "tool-render_ui",
    toolCallId: "call-1",
    state,
    input: {},
    output,
  } as UIMessage["parts"][number];
}

function reply(parts: UIMessage["parts"]): UIMessage {
  return { id: "assistant-1", role: "assistant", parts };
}

let client: QueryClient;

beforeEach(() => {
  client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
});

afterEach(async () => {
  await cleanup();
  client.clear();
  jest.clearAllMocks();
});

async function renderBubble(
  message: UIMessage,
  { replyText = null, onSend = jest.fn(() => true) }: { replyText?: string | null; onSend?: jest.Mock } = {},
) {
  await render(
    <GestureHandlerRootView>
      <QueryClientProvider client={client}>
        <MessageBubble
        message={message}
        sessionID="session-1"
        expertID={null}
        replyText={replyText}
        isBusy={false}
        onSend={onSend}
          onToast={() => undefined}
        />
      </QueryClientProvider>
    </GestureHandlerRootView>,
  );
  return onSend;
}

it("draws a visual answer as cards, not as a step", async () => {
  await renderBubble(
    reply([
      { type: "text", text: "Here is the week.", state: "done" },
      renderUIPart({
        type: "ui_blocks",
        blocks: [
          {
            type: "stats",
            items: [
              { label: "Signups", value: "1,240", change: "+12%", tone: "positive" },
              { label: "Churn", value: "3.1%", tone: "negative" },
            ],
          },
          {
            type: "timeline",
            title: "Launch plan",
            items: [
              { date: "Mon", title: "Draft the post", status: "ok" },
              { date: "Tue", title: "Review", status: "warning", detail: "Waiting on legal" },
            ],
          },
          {
            type: "workflow_diagram",
            steps: [
              { label: "Fetch leads", status: "ok" },
              { label: "Send emails", detail: "3 bounced", status: "error" },
            ],
          },
          { type: "table", columns: ["Plan", "Seats"], rows: [["Pro", "12"]] },
          { type: "made_up_block", items: [] },
        ],
      }),
    ]),
  );

  expect(screen.getByText("Here is the week.")).toBeTruthy();
  expect(screen.getByText("1,240")).toBeTruthy();
  expect(screen.getByText("+12%")).toBeTruthy();
  expect(screen.getByText("LAUNCH PLAN")).toBeTruthy();
  expect(screen.getByText("Needs attention")).toBeTruthy();
  expect(screen.getByText("Waiting on legal")).toBeTruthy();
  expect(screen.getByLabelText("Send emails, 3 bounced, Problem")).toBeTruthy();
  expect(screen.getByText("Problem")).toBeTruthy();
  expect(screen.getAllByText("Pro").length).toBeGreaterThan(0);
  expect(screen.queryByRole("button", { name: /step/ })).toBeNull();
});

it("describes a chart point by point for a screen reader", async () => {
  await renderBubble(
    reply([
      renderUIPart(
        JSON.stringify({
          type: "ui_blocks",
          blocks: [
            {
              type: "chart",
              title: "Revenue",
              kind: "line",
              x_labels: ["Jan", "Feb"],
              series: [{ name: "Revenue", values: [10, 20] }],
              unit: "k",
            },
          ],
        }),
      ),
    ]),
  );

  expect(screen.getByLabelText("Revenue. Revenue, Jan: 10 k, Feb: 20 k")).toBeTruthy();
});

it("sends a picked option as the reply, once", async () => {
  const onSend = await renderBubble(
    reply([
      renderUIPart({
        type: "ui_blocks",
        blocks: [
          {
            type: "options",
            items: [
              { title: "Draft the email", description: "I'll write it for you to check" },
              { title: "Skip it", tone: "warning" },
            ],
          },
        ],
      }),
    ]),
  );

  await fireEvent.press(screen.getByRole("button", { name: "Draft the email" }));
  await fireEvent.press(screen.getByRole("button", { name: "Skip it" }));

  expect(onSend).toHaveBeenCalledTimes(1);
  expect(onSend).toHaveBeenCalledWith("Draft the email");
  expect(track).toHaveBeenCalledWith("visual_option_clicked");
  expect(screen.getByRole("button", { name: "Skip it" })).toBeDisabled();
});

it("keeps options settled once the chat has moved on", async () => {
  const onSend = await renderBubble(
    reply([
      renderUIPart({
        type: "ui_blocks",
        blocks: [{ type: "options", items: [{ title: "Yes" }, { title: "No" }] }],
      }),
    ]),
    { replyText: "Something else" },
  );

  await fireEvent.press(screen.getByRole("button", { name: "Yes" }));
  expect(onSend).not.toHaveBeenCalled();
});

it("shows nothing for a visual answer the server refused", async () => {
  await renderBubble(
    reply([
      { type: "text", text: "Done.", state: "done" },
      renderUIPart({ type: "error", message: "Invalid blocks." }),
    ]),
  );

  expect(screen.getByText("Done.")).toBeTruthy();
  expect(screen.queryByRole("button", { name: /step/ })).toBeNull();
});

it("loads a gallery's workspace images with the user's token", async () => {
  await renderBubble(
    reply([
      renderUIPart({
        type: "ui_blocks",
        blocks: [
          {
            type: "gallery",
            title: "Logo ideas",
            images: [{ src: `workspace://${FILE_ID}#image/png`, caption: "Round logo" }],
          },
        ],
      }),
    ]),
  );

  const tile = await screen.findByRole("imagebutton", { name: "Round logo" });
  const [image] = await screen.findAllByTestId("expo-image");
  expect(image.props.source).toEqual({
    uri: fileDownloadURL(FILE_ID),
    headers: { Authorization: "Bearer test-token" },
  });

  await fireEvent.press(tile);
  expect(await screen.findByRole("button", { name: "Close" })).toBeTruthy();
});
