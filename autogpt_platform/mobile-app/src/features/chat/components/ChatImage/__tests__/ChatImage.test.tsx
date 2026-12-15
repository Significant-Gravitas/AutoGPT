import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, fireEvent, render, screen } from "@testing-library/react-native";

import { fileDownloadURL } from "@/lib/api/workspace";
import { getAccessToken } from "@/lib/auth/token";

import { ChatImage } from "../ChatImage";
import { chatImageSource } from "../helpers";

jest.mock("@/lib/auth/token", () => ({
  assertSameSession: jest.fn(),
  clearAccessToken: jest.fn(),
  getAccessToken: jest.fn(async () => "test-token"),
  sessionMark: jest.fn(() => "session-1"),
}));
jest.mock("react-native-safe-area-context", () =>
  jest.requireActual("react-native-safe-area-context/jest/mock").default,
);
jest.mock("@/components/Icon", () => ({ Icon: () => null }));
// A plain view that keeps the props it was given, so a test can read the source.
jest.mock("expo-image", () => {
  const { View } = jest.requireActual("react-native");
  return { Image: (props: object) => <View testID="expo-image" {...props} /> };
});

const FILE_ID = "0f8fad5b-d9cb-469f-a165-70867728950e";

let client: QueryClient;

beforeEach(() => {
  client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
});

afterEach(async () => {
  await cleanup();
  client.clear();
});

// What the chat's markdown renderer does with `![label](uri)`.
async function renderMarkdownImage(uri: string, label: string) {
  const source = chatImageSource(uri);
  if (!source) throw new Error(`no image for ${uri}`);
  await render(
    <QueryClientProvider client={client}>
      <ChatImage source={source} label={label} />
    </QueryClientProvider>,
  );
}

function shownImages() {
  return screen.queryAllByTestId("expo-image");
}

it("shows a workspace image inline with the user's token and opens it full screen", async () => {
  await renderMarkdownImage(`workspace://${FILE_ID}#image/png`, "Sales chart");

  const image = await screen.findByRole("imagebutton", { name: "Sales chart" });
  expect((await screen.findByTestId("expo-image")).props.source).toEqual({
    uri: fileDownloadURL(FILE_ID),
    headers: { Authorization: "Bearer test-token" },
  });

  await fireEvent.press(image);
  expect(await screen.findByRole("button", { name: "Close" })).toBeTruthy();
});

it("falls back to the label when a workspace image won't load", async () => {
  await renderMarkdownImage(`workspace://${FILE_ID}`, "Sales chart");
  await fireEvent(await screen.findByTestId("expo-image"), "error");
  // The first failure tries once more with fresh headers; the second gives up.
  await fireEvent(await screen.findByTestId("expo-image"), "error");

  expect(await screen.findByText("Sales chart")).toBeTruthy();
  expect(shownImages()).toHaveLength(0);
});

it("falls back to the label when there is no token to load a workspace image with", async () => {
  jest.mocked(getAccessToken).mockRejectedValueOnce(new Error("offline"));
  await renderMarkdownImage(`workspace://${FILE_ID}`, "Sales chart");

  expect(await screen.findByText("Sales chart")).toBeTruthy();
  expect(shownImages()).toHaveLength(0);
});

it("loads an image from another site only after a tap", async () => {
  await renderMarkdownImage("https://images.example.com/cat.png?id=1", "A cat");

  expect(shownImages()).toHaveLength(0);
  expect(screen.getByText("images.example.com · Tap to show")).toBeTruthy();

  await fireEvent.press(screen.getByRole("button", { name: "Show image from images.example.com" }));

  expect(shownImages()[0].props.source).toEqual({ uri: "https://images.example.com/cat.png?id=1" });
});

it.each([
  ["workspace://abc#video/mp4"],
  ["data:image/png;base64,AAAA"],
  ["/relative.png"],
  ["javascript:alert(1)"],
  ["https://trusted.example.com\\@evil.example.com/a.png"],
  ["https://user@evil.example.com/a.png"],
  ["https://trusted.example.com @evil.example.com/a.png"],
  ["https://evil.example.com%2f@trusted.example.com/a.png"],
  ["https://trusted.example.com/a.png\nhttps://evil.example.com"],
  ["https://trusted.example.com/a\u0000.png"],
])("leaves %s as its alt text", (uri) => {
  expect(chatImageSource(uri)).toBeNull();
});

it("names the host the image is fetched from", () => {
  expect(chatImageSource("https://Images.Example.com:8443/cat.png?u=a@b#x")).toEqual({
    kind: "web",
    uri: "https://Images.Example.com:8443/cat.png?u=a@b#x",
    host: "images.example.com",
  });
});
