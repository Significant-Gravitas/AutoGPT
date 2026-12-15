import type { ShareIntent } from "expo-share-intent";

import {
  isOwnCopy,
  isShareLink,
  shareKey,
  shareMessage,
  sharedContent,
} from "../helpers";

function intent(overrides: Partial<ShareIntent>): ShareIntent {
  return { files: null, text: null, webUrl: null, type: null, ...overrides };
}

describe("sharedContent", () => {
  it("puts a page's title above its link", () => {
    const content = sharedContent(
      intent({
        type: "weburl",
        text: "https://example.com/post",
        webUrl: "https://example.com/post",
        meta: { title: "A post" },
      }),
    );
    expect(content).toEqual({ text: "A post\nhttps://example.com/post", files: [] });
  });

  it("keeps text that already names its title as it is", () => {
    const content = sharedContent(
      intent({
        type: "weburl",
        text: "A post https://example.com/post",
        webUrl: "https://example.com/post",
        meta: { title: "A post" },
      }),
    );
    expect(content.text).toBe("A post https://example.com/post");
  });

  it("turns shared files into files to upload, shrinking photos first", () => {
    const content = sharedContent(
      intent({
        type: "media",
        files: [
          {
            path: "file:///group/abc.jpg",
            fileName: "IMG_1.jpg",
            mimeType: "image/jpeg",
            size: 2000,
            width: null,
            height: null,
            duration: null,
          },
          {
            path: "file:///group/report.pdf",
            fileName: "",
            mimeType: "",
            size: null,
            width: null,
            height: null,
            duration: null,
          },
        ],
      }),
    );
    expect(content.text).toBeNull();
    expect(content.files).toEqual([
      {
        name: "IMG_1.jpg",
        uri: "file:///group/abc.jpg",
        mimeType: "image/jpeg",
        size: 2000,
        isImage: true,
        shrinkFirst: true,
      },
      {
        name: "report.pdf",
        uri: "file:///group/report.pdf",
        mimeType: "application/octet-stream",
        size: undefined,
        isImage: false,
        shrinkFirst: false,
      },
    ]);
  });

  it("finds nothing to send in an empty share", () => {
    expect(sharedContent(intent({ type: "file", files: [] }))).toEqual({
      text: null,
      files: [],
    });
  });
});

describe("shareMessage", () => {
  it("puts the note first", () => {
    expect(shareMessage("  Sum this up ", "https://example.com")).toBe(
      "Sum this up\n\nhttps://example.com",
    );
  });

  it("sends the shared text alone without a note, and the note alone without text", () => {
    expect(shareMessage("", "https://example.com")).toBe("https://example.com");
    expect(shareMessage("Look at these", null)).toBe("Look at these");
  });
});

it("tells shares apart by what they carry", () => {
  expect(shareKey({ text: "a", files: [] })).not.toBe(shareKey({ text: "b", files: [] }));
});

describe("isShareLink", () => {
  it("knows the share extension's link and nothing else", () => {
    expect(isShareLink("autogpt-app://dataUrl=autogpt-appShareKey?nonce=1#media")).toBe(true);
    expect(isShareLink("autogpt-app://integrations/oauth?code=1")).toBe(false);
    expect(isShareLink("/chat/abc")).toBe(false);
  });
});

describe("isOwnCopy", () => {
  const roots = ["file:///containers/group.co.agpt/", "file:///data/app/cache"];

  it("deletes only inside the app's own folders", () => {
    expect(isOwnCopy("file:///containers/group.co.agpt/abc.jpg", roots)).toBe(true);
    expect(isOwnCopy("file:///data/app/cache/IMG_1.jpg", roots)).toBe(true);
    expect(isOwnCopy("file:///storage/emulated/0/Download/report.pdf", roots)).toBe(false);
    expect(isOwnCopy("file:///data/app/cache-other/a.jpg", roots)).toBe(false);
    expect(isOwnCopy("file:///data/app/cache/../files/a.jpg", roots)).toBe(false);
  });
});
