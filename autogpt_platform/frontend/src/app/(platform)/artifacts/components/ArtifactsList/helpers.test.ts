import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";

import {
  deriveFileOrigin,
  downloadFileBlob,
  formatDayLabel,
  formatFileSize,
  formatRelativeDate,
  getEmptyMessage,
  getFileDownloadUrl,
  getFilePreviewUrl,
  getFileSource,
  getFileTypeIcon,
  getFileTypeLabel,
  getPreviewKind,
  isCodeFile,
} from "./helpers";

describe("deriveFileOrigin", () => {
  test("extracts session id from /sessions/<id>/...", () => {
    const origin = deriveFileOrigin("/sessions/abc-123/notes.txt");
    expect(origin.kind).toBe("session");
    if (origin.kind === "session") {
      expect(origin.sessionId).toBe("abc-123");
      expect(origin.href).toBe(
        "/copilot?sessionId=abc-123&organizationId=__personal__&teamId=__org_home__",
      );
    }
  });

  test("url-encodes session ids that contain special characters", () => {
    const origin = deriveFileOrigin("/sessions/has space/x");
    expect(origin.kind).toBe("session");
    if (origin.kind === "session") {
      expect(origin.href).toBe(
        "/copilot?sessionId=has+space&organizationId=__personal__&teamId=__org_home__",
      );
    }
  });

  test("falls back to builder for non-session paths", () => {
    expect(deriveFileOrigin("/uploads/file.txt")).toEqual({
      kind: "builder",
      href: "/build?organizationId=__personal__&teamId=__org_home__",
    });
  });

  test("handles undefined safely", () => {
    expect(deriveFileOrigin(undefined)).toEqual({
      kind: "builder",
      href: "/build?organizationId=__personal__&teamId=__org_home__",
    });
  });

  test("a literal /sessions path without a child segment is not a session", () => {
    expect(deriveFileOrigin("/sessions/")).toEqual({
      kind: "builder",
      href: "/build?organizationId=__personal__&teamId=__org_home__",
    });
  });
});

describe("getFileDownloadUrl", () => {
  test("url-encodes the file id", () => {
    expect(getFileDownloadUrl("a/b c")).toBe(
      "/api/proxy/api/workspace/files/a%2Fb%20c/download",
    );
  });
});

describe("getFilePreviewUrl", () => {
  test("returns the base url with no query when no opts are given", () => {
    expect(getFilePreviewUrl("f1", {})).toBe(
      "/api/proxy/api/workspace/files/f1/preview",
    );
  });

  test("adds the width param", () => {
    expect(getFilePreviewUrl("f1", { width: 400 })).toBe(
      "/api/proxy/api/workspace/files/f1/preview?w=400",
    );
  });

  test("adds the bytes param", () => {
    expect(getFilePreviewUrl("f1", { bytes: 4096 })).toBe(
      "/api/proxy/api/workspace/files/f1/preview?bytes=4096",
    );
  });

  test("combines width and bytes and url-encodes the id", () => {
    expect(getFilePreviewUrl("a b", { width: 400, bytes: 4096 })).toBe(
      "/api/proxy/api/workspace/files/a%20b/preview?w=400&bytes=4096",
    );
  });
});

describe("downloadFileBlob", () => {
  const realCreate = URL.createObjectURL;
  const realRevoke = URL.revokeObjectURL;

  afterEach(() => {
    vi.restoreAllMocks();
    URL.createObjectURL = realCreate;
    URL.revokeObjectURL = realRevoke;
  });

  test("fetches the download url and triggers an anchor click", async () => {
    URL.createObjectURL = vi.fn(() => "blob:mock");
    URL.revokeObjectURL = vi.fn();
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(new Response(new Blob(["hi"]), { status: 200 }));
    const clickSpy = vi
      .spyOn(HTMLAnchorElement.prototype, "click")
      .mockImplementation(() => {});

    await downloadFileBlob("file 1", "out.txt", "org-1", "team-1");

    expect(fetchMock).toHaveBeenCalledWith(
      "/api/proxy/api/workspace/files/file%201/download",
      { headers: { "X-Org-Id": "org-1", "X-Team-Id": "team-1" } },
    );
    expect(clickSpy).toHaveBeenCalled();
    expect(URL.createObjectURL).toHaveBeenCalled();
  });

  test("throws when the response is not ok", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response("nope", { status: 404 }),
    );

    await expect(downloadFileBlob("f", "n", null, null)).rejects.toThrow(/404/);
  });
});

describe("formatFileSize", () => {
  test.each([
    [0, "0 B"],
    [-100, "0 B"],
    [Number.NaN, "0 B"],
    [Number.POSITIVE_INFINITY, "0 B"],
    [500, "500 B"],
    [1024, "1.0 KB"],
    [1024 * 1024, "1.0 MB"],
    [1024 * 1024 * 1024, "1.0 GB"],
    [1024 * 1024 * 1024 * 1024, "1.0 TB"],
  ])("formatFileSize(%s) === %s", (bytes, expected) => {
    expect(formatFileSize(bytes)).toBe(expected);
  });
});

describe("formatRelativeDate", () => {
  beforeEach(() => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date("2026-05-29T12:00:00Z"));
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  test("returns dash for invalid dates", () => {
    expect(formatRelativeDate("not-a-date")).toBe("—");
  });

  test("under a minute reads as 'just now'", () => {
    expect(formatRelativeDate("2026-05-29T11:59:30Z")).toBe("just now");
  });

  test("between 1 and 60 minutes reads in minutes", () => {
    expect(formatRelativeDate("2026-05-29T11:55:00Z")).toBe("5m ago");
  });

  test("between 1 and 24 hours reads in hours", () => {
    expect(formatRelativeDate("2026-05-29T08:00:00Z")).toBe("4h ago");
  });

  test("between 1 and 7 days reads in days", () => {
    expect(formatRelativeDate("2026-05-27T12:00:00Z")).toBe("2d ago");
  });

  test("older than 7 days reads as a date with the current year hidden", () => {
    const out = formatRelativeDate("2026-04-01T12:00:00Z");
    expect(out).toMatch(/Apr 1/);
    expect(out).not.toMatch(/2026/);
  });

  test("older than 7 days from a previous year includes the year", () => {
    const out = formatRelativeDate("2024-04-01T12:00:00Z");
    expect(out).toMatch(/2024/);
  });

  test("accepts Date instances directly", () => {
    expect(formatRelativeDate(new Date("2026-05-29T11:55:00Z"))).toBe("5m ago");
  });
});

describe("getFileTypeLabel + getFileTypeIcon", () => {
  test.each([
    ["image/png", "Image"],
    ["video/mp4", "Video"],
    ["audio/mpeg", "Audio"],
    ["application/pdf", "PDF document"],
    ["text/html", "Web page"],
    ["application/xhtml+xml", "Web page"],
    ["text/csv", "Spreadsheet"],
    [
      "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
      "Spreadsheet",
    ],
    ["application/json", "JSON data"],
    ["text/markdown", "Markdown"],
    ["text/plain", "Document"],
    ["application/octet-stream", "Generated file"],
    [undefined, "Generated file"],
  ])("getFileTypeLabel(%s) === %s", (mime, expected) => {
    expect(getFileTypeLabel(mime)).toBe(expected);
  });

  test("returns a callable icon component for every known mime family", () => {
    for (const mime of [
      "image/png",
      "video/mp4",
      "application/pdf",
      "text/html",
      "text/csv",
      "application/json",
      "text/markdown",
      "application/octet-stream",
      undefined,
    ]) {
      const Icon = getFileTypeIcon(mime);
      expect(typeof Icon).toBe("object");
    }
  });

  test.each([
    [
      "application/vnd.openxmlformats-officedocument.presentationml.presentation",
      undefined,
      "Presentation",
    ],
    ["application/vnd.ms-powerpoint", undefined, "Presentation"],
    [
      "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
      undefined,
      "Document",
    ],
    ["application/msword", undefined, "Document"],
    ["text/plain", "deck.pptx", "Presentation"],
    ["application/octet-stream", "deck.ppt", "Presentation"],
    [undefined, "report.docx", "Document"],
    ["application/octet-stream", "report.doc", "Document"],
    ["application/octet-stream", "sheet.xlsx", "Spreadsheet"],
    [undefined, "sheet.xls", "Spreadsheet"],
  ])("getFileTypeLabel(%s, %s) === %s", (mime, name, expected) => {
    expect(getFileTypeLabel(mime, name)).toBe(expected);
  });

  test("office files get their own icons, by MIME or by extension", () => {
    const presentation = getFileTypeIcon(
      "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    );
    expect(getFileTypeIcon("text/plain", "deck.pptx")).toBe(presentation);
    expect(getFileTypeIcon(undefined, "report.docx")).toBe(
      getFileTypeIcon("text/plain"),
    );
    expect(getFileTypeIcon("application/octet-stream", "sheet.xlsx")).toBe(
      getFileTypeIcon("text/csv"),
    );
    expect(presentation).not.toBe(getFileTypeIcon("application/octet-stream"));
  });
});

describe("getPreviewKind", () => {
  test("images under the 10MB cap preview as 'image'", () => {
    expect(getPreviewKind("image/png", 1_000)).toBe("image");
  });

  test("images over the cap suppress the preview", () => {
    expect(getPreviewKind("image/png", 20_000_000)).toBe("none");
  });

  test("videos under the cap preview as 'video'", () => {
    expect(getPreviewKind("video/mp4", 1_000_000)).toBe("video");
  });

  test("videos over the cap suppress the preview", () => {
    expect(getPreviewKind("video/mp4", 800_000_000)).toBe("none");
  });

  test.each([
    "text/plain",
    "text/html",
    "application/xml",
    "application/javascript",
    "application/typescript",
    "application/yaml",
  ])("text-like mime '%s' under cap previews as 'text'", (mt) => {
    expect(getPreviewKind(mt, 1_000)).toBe("text");
  });

  test("markdown previews as 'markdown' so the card renders its content", () => {
    expect(getPreviewKind("text/markdown", 1_000)).toBe("markdown");
    expect(getPreviewKind("text/plain", 1_000, "README.md")).toBe("markdown");
    expect(getPreviewKind("application/octet-stream", 1_000, "notes.mdx")).toBe(
      "markdown",
    );
  });

  test("csv previews as 'csv'", () => {
    expect(getPreviewKind("text/csv", 1_000)).toBe("csv");
    expect(getPreviewKind("text/plain", 1_000, "data.csv")).toBe("csv");
  });

  test("json previews as 'json'", () => {
    expect(getPreviewKind("application/json", 1_000)).toBe("json");
    expect(getPreviewKind("text/plain", 1_000, "data.json")).toBe("json");
  });

  test("pdf previews as 'pdf' by mime or extension", () => {
    expect(getPreviewKind("application/pdf", 1_000)).toBe("pdf");
    expect(getPreviewKind("application/octet-stream", 1_000, "x.pdf")).toBe(
      "pdf",
    );
  });

  test("office openxml docs preview as 'office'", () => {
    expect(
      getPreviewKind(
        "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        1_000,
      ),
    ).toBe("office");
    expect(getPreviewKind("application/octet-stream", 1_000, "deck.pptx")).toBe(
      "office",
    );
  });

  test("ics/vcard preview as cards only under the 50KB cap", () => {
    expect(getPreviewKind("text/calendar", 1_000, "e.ics")).toBe("ics");
    expect(getPreviewKind("text/vcard", 1_000, "c.vcf")).toBe("vcard");
    expect(getPreviewKind("text/calendar", 200_000, "e.ics")).toBe("none");
  });

  test("svg images are treated as text, not raster image", () => {
    expect(getPreviewKind("image/svg+xml", 1_000)).toBe("text");
  });

  test("large text/csv still previews (fetch is byte-capped)", () => {
    expect(getPreviewKind("text/plain", 5_000_000)).toBe("text");
    expect(getPreviewKind("text/csv", 5_000_000)).toBe("csv");
  });

  test("text/csv over the 50MB backend ceiling suppresses the preview", () => {
    expect(getPreviewKind("text/plain", 60_000_000)).toBe("none");
    expect(getPreviewKind("text/csv", 60_000_000)).toBe("none");
  });

  test("images/pdf over the backend ceiling suppress the preview", () => {
    expect(getPreviewKind("image/png", 11_000_000)).toBe("none");
    expect(getPreviewKind("application/pdf", 60_000_000)).toBe("none");
  });

  test("unknown binary mime types return 'none'", () => {
    expect(getPreviewKind("application/octet-stream", 100)).toBe("none");
  });

  test("undefined mime returns 'none'", () => {
    expect(getPreviewKind(undefined, 100)).toBe("none");
  });
});

describe("source code files (`.ts` → video/mp2t MIME)", () => {
  test("isCodeFile matches code extensions, not media", () => {
    expect(isCodeFile("main.ts")).toBe(true);
    expect(isCodeFile("App.tsx")).toBe(true);
    expect(isCodeFile("script.py")).toBe(true);
    expect(isCodeFile("style.css")).toBe(true);
    expect(isCodeFile("clip.mp4")).toBe(false);
    expect(isCodeFile("photo.png")).toBe(false);
    expect(isCodeFile("notes.txt")).toBe(false);
    expect(isCodeFile(undefined)).toBe(false);
  });

  test("a .ts file with video/mp2t MIME previews as text, not video", () => {
    expect(getPreviewKind("video/mp2t", 1_000, "main.ts")).toBe("text");
  });

  test("a .ts file labels as Code, not Video", () => {
    expect(getFileTypeLabel("video/mp2t", "main.ts")).toBe("Code");
  });

  test("a .ts file uses the code icon, not the video-camera icon", () => {
    const codeIcon = getFileTypeIcon("video/mp2t", "main.ts");
    const videoIcon = getFileTypeIcon("video/mp4", "clip.mp4");
    expect(codeIcon).not.toBe(videoIcon);
  });
});

describe("formatDayLabel", () => {
  beforeEach(() => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date("2026-06-15T12:00:00"));
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  test("returns a dash for invalid dates", () => {
    expect(formatDayLabel("not-a-date")).toBe("—");
  });

  test("labels the current day as Today", () => {
    expect(formatDayLabel("2026-06-15T00:30:00")).toBe("Today");
  });

  test("labels the previous day as Yesterday, even late at night", () => {
    expect(formatDayLabel("2026-06-14T23:59:00")).toBe("Yesterday");
  });

  test("falls back to a short date within the current year", () => {
    const out = formatDayLabel("2026-03-02T10:00:00");
    expect(out).toMatch(/Mar/);
    expect(out).toContain("2");
    expect(out).not.toContain("2026");
  });

  test("includes the year for older dates", () => {
    expect(formatDayLabel("2025-03-02T10:00:00")).toContain("2025");
  });

  test("accepts Date instances", () => {
    expect(formatDayLabel(new Date("2026-06-15T09:00:00"))).toBe("Today");
  });
});

describe("getEmptyMessage", () => {
  test("prefers the search message", () => {
    expect(
      getEmptyMessage({
        hasSearchTerm: true,
        isInFolder: true,
        hasFolders: true,
      }),
    ).toBe("No files match your search");
  });

  test("describes an empty folder", () => {
    expect(
      getEmptyMessage({
        hasSearchTerm: false,
        isInFolder: true,
        hasFolders: false,
      }),
    ).toBe("This folder is empty");
  });

  test("describes a root that only holds folders", () => {
    expect(
      getEmptyMessage({
        hasSearchTerm: false,
        isInFolder: false,
        hasFolders: true,
      }),
    ).toBe("No files at the root yet");
  });

  test("describes an empty workspace", () => {
    expect(
      getEmptyMessage({
        hasSearchTerm: false,
        isInFolder: false,
        hasFolders: false,
      }),
    ).toBe("No files yet");
  });
});

describe("getEmptyMessage - nested folders and the expert filter", () => {
  test("a folder with subfolders but no direct files says so", () => {
    expect(
      getEmptyMessage({
        hasSearchTerm: false,
        isInFolder: true,
        hasFolders: true,
      }),
    ).toBe("No files directly in this folder");
  });

  test("a folder with neither is simply empty", () => {
    expect(
      getEmptyMessage({
        hasSearchTerm: false,
        isInFolder: true,
        hasFolders: false,
      }),
    ).toBe("This folder is empty");
  });

  test("an expert filter inside a folder names the expert and says 'here'", () => {
    expect(
      getEmptyMessage({
        hasSearchTerm: false,
        isInFolder: true,
        hasFolders: false,
        hasExpertFilter: true,
        expertName: "Maria",
      }),
    ).toBe("No files from Maria here");
  });

  test("an expert filter at a root with folders says 'here' too", () => {
    expect(
      getEmptyMessage({
        hasSearchTerm: false,
        isInFolder: false,
        hasFolders: true,
        hasExpertFilter: true,
        expertName: "Maria",
      }),
    ).toBe("No files from Maria here");
  });

  test("an expert filter with nowhere else to look keeps 'yet'", () => {
    expect(
      getEmptyMessage({
        hasSearchTerm: false,
        isInFolder: false,
        hasFolders: false,
        hasExpertFilter: true,
        expertName: "Maria",
      }),
    ).toBe("No files from this expert yet");
  });

  test("falls back to 'this expert' when the name is unknown", () => {
    expect(
      getEmptyMessage({
        hasSearchTerm: false,
        isInFolder: true,
        hasFolders: false,
        hasExpertFilter: true,
        expertName: null,
      }),
    ).toBe("No files from this expert here");
  });
});

describe("getFileSource", () => {
  const base = {
    path: "/report.md",
    origin: "generated" as const,
    expert_id: null,
    session_id: null,
    session_title: null,
    organization_id: null,
    team_id: null,
  };

  test("a personal chat file is Otto's, linked to its chat", () => {
    expect(
      getFileSource({
        ...base,
        path: "/sessions/s1/report.md",
        session_id: "s1",
        session_title: "  Q3 plan  ",
      }),
    ).toEqual({
      label: "Otto",
      chat: {
        title: "Q3 plan",
        href: "/copilot?sessionId=s1&organizationId=__personal__&teamId=__org_home__",
      },
    });
  });

  test("an untitled chat still gets a link", () => {
    expect(
      getFileSource({
        ...base,
        path: "/sessions/s1/report.md",
        session_id: "s1",
      }).chat,
    ).toEqual({
      title: "Untitled chat",
      href: "/copilot?sessionId=s1&organizationId=__personal__&teamId=__org_home__",
    });
  });

  test("a chat link opens the chat in the file's organization and team", () => {
    expect(
      getFileSource({
        ...base,
        path: "/sessions/s1/report.md",
        session_id: "s1",
        organization_id: "org-1",
        team_id: "team-1",
      }).chat?.href,
    ).toBe("/copilot?sessionId=s1&organizationId=org-1&teamId=team-1");
  });

  test("an expert's chat file leaves the name to the expert badge", () => {
    const source = getFileSource({
      ...base,
      path: "/sessions/s1/report.md",
      expert_id: "expert-a",
      session_id: "s1",
      session_title: "Launch",
    });
    expect(source.label).toBeNull();
    expect(source.chat?.title).toBe("Launch");
  });

  test("a file in a chat the API left out has no link and no reason given", () => {
    expect(
      getFileSource({ ...base, path: "/sessions/gone/report.md" }),
    ).toEqual({ label: "Chat unavailable", chat: null });
  });

  test("labels files made outside a chat by where they came from", () => {
    expect(getFileSource({ ...base, origin: "uploaded" })).toEqual({
      label: "Upload",
      chat: null,
    });
    expect(getFileSource(base)).toEqual({ label: "Builder", chat: null });
  });
});
