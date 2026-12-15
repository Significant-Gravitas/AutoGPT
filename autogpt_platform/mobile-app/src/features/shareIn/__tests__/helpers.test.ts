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

const COPY_FOLDERS = ["file:///group/"];

describe("sharedContent", () => {
  it("puts a page's title above its link", () => {
    const content = sharedContent(
      intent({
        type: "weburl",
        text: "https://example.com/post",
        webUrl: "https://example.com/post",
        meta: { title: "A post" },
      }),
      COPY_FOLDERS,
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
      COPY_FOLDERS,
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
      COPY_FOLDERS,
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
    expect(sharedContent(intent({ type: "file", files: [] }), COPY_FOLDERS)).toEqual({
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

  it("deletes only the share's own copies", () => {
    expect(isOwnCopy("file:///containers/group.co.agpt/abc.jpg", roots)).toBe(true);
    expect(isOwnCopy("file:///data/app/cache/IMG_1.jpg", roots)).toBe(true);
    // Android hands the copy back as a plain path.
    expect(isOwnCopy("/data/app/cache/IMG_1.jpg", roots)).toBe(true);
  });

  it.each([
    ["the person's own file", "file:///storage/emulated/0/Download/report.pdf"],
    ["a folder beside the cache", "file:///data/app/cache-other/a.jpg"],
    ["a folder inside the cache", "file:///data/app/cache/images/a.jpg"],
    ["a climb out of the cache", "file:///data/app/cache/../files/a.jpg"],
    ["an escaped climb", "file:///data/app/cache/%2e%2e/files/a.jpg"],
    ["a trailing climb", "file:///data/app/cache/.."],
    ["a doubled slash", "file:///data/app/cache//a.jpg"],
    ["a backslash", "file:///data/app/cache/..\\files\\a.jpg"],
    ["a broken escape", "file:///data/app/cache/%E0%A4%A.jpg"],
  ])("never deletes %s", (_, uri) => {
    expect(isOwnCopy(uri, roots)).toBe(false);
  });
});

describe("files another app hands over", () => {
  function shared(path: string) {
    const files = [
      { path, fileName: "a.db", mimeType: "", size: null, width: null, height: null, duration: null },
    ];
    return sharedContent(intent({ type: "file", files }), ["/data/user/0/app/cache/"]).files;
  }

  it("reads the share's own copies and files in the phone's shared storage", () => {
    expect(shared("/data/user/0/app/cache/FILE_1.pdf")).toHaveLength(1);
    expect(shared("/storage/emulated/0/Download/report.pdf")).toHaveLength(1);
  });

  it.each([
    ["the app's private files", "/data/user/0/app/files/SQLite/chats.db"],
    ["the same files by their other name", "/data/data/app/files/SQLite/chats.db"],
    ["a cache subfolder", "/data/user/0/app/cache/http-cache/entry"],
    ["a climb out of shared storage", "/storage/../data/user/0/app/files/chats.db"],
  ])("refuses %s", (_, path) => {
    expect(shared(path)).toEqual([]);
  });
});
