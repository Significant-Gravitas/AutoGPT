import {
  computerTitle,
  desktopStreamLink,
  isViewerNavigation,
  previewURL,
} from "../helpers";

const API = "https://backend.example.com";
const LINK = "/api/proxy/api/desktop-preview?token=gAAAAAB_abc-123%3D%3D";
const START = `${API}/api/desktop-preview?token=gAAAAAB_abc-123%3D%3D`;

describe("previewURL", () => {
  it("opens the web's link on the backend, without the web's proxy", () => {
    expect(previewURL(LINK, API)).toBe(START);
  });

  it.each([
    ["another route", "/api/proxy/api/other?token=abc"],
    ["another origin", "https://evil.example.com/api/proxy/api/desktop-preview?token=abc"],
    ["a protocol-relative link", "//evil.example.com/api/proxy/api/desktop-preview?token=abc"],
    ["a second parameter", "/api/proxy/api/desktop-preview?token=abc&next=https://evil.example.com"],
    ["an empty token", "/api/proxy/api/desktop-preview?token="],
    ["a raw stream URL", "https://6080-box.e2b.app/vnc.html?password=secret"],
  ])("refuses %s", (_case, link) => {
    expect(previewURL(link, API)).toBeNull();
  });
});

describe("desktopStreamLink", () => {
  const stream = { kind: "desktop_stream", url: LINK, sandbox_id: "box", requires_auth: true };

  it("reads start_desktop's result, parsed or as stored text", () => {
    const output = { type: "desktop_stream", desktop_stream: stream };
    expect(desktopStreamLink(output)).toBe(LINK);
    expect(desktopStreamLink(JSON.stringify(output))).toBe(LINK);
  });

  it("reads a stream on its own", () => {
    expect(desktopStreamLink(stream)).toBe(LINK);
  });

  it("ignores other results and other links", () => {
    expect(desktopStreamLink({ type: "error", message: "no" })).toBeNull();
    expect(desktopStreamLink("not json")).toBeNull();
    expect(
      desktopStreamLink({ ...stream, url: "https://6080-box.e2b.app/vnc.html?password=secret" }),
    ).toBeNull();
  });
});

describe("isViewerNavigation", () => {
  it("allows the preview route and the stream page it redirects to", () => {
    expect(isViewerNavigation(START, START)).toBe(true);
    expect(isViewerNavigation("https://6080-box.e2b.app/vnc.html?autoconnect=true", START)).toBe(
      true,
    );
  });

  it("refuses anything else", () => {
    expect(isViewerNavigation("https://evil.example.com/", START)).toBe(false);
    expect(isViewerNavigation("http://6080-box.e2b.app/vnc.html", START)).toBe(false);
    expect(isViewerNavigation(`${API}/api/experts`, START)).toBe(false);
    expect(isViewerNavigation("javascript:alert(1)", START)).toBe(false);
    expect(isViewerNavigation("not a url", START)).toBe(false);
  });
});

describe("computerTitle", () => {
  it("names whose computer it is when known", () => {
    expect(computerTitle("Ada")).toBe("Ada's computer");
    expect(computerTitle(null)).toBe("Live screen");
  });
});
