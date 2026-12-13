import {
  computerTitle,
  desktopStreamLink,
  isViewerNavigation,
  previewToken,
  STREAM_ENDED_MESSAGE,
  streamPageURL,
  WATCH_STREAM_SCRIPT,
} from "../helpers";

const LINK = "/api/proxy/api/internal/desktop-preview?token=gAAAAAB_abc-123%3D%3D";
const STREAM = "https://6080-box.e2b.app/vnc.html?autoconnect=true&password=secret";

describe("previewToken", () => {
  it.each([
    ["the web's link", LINK],
    ["a link from before the move to /api/internal", "/api/proxy/api/desktop-preview?token=gAAAAAB_abc-123%3D%3D"],
  ])("reads the token from %s, still encoded", (_case, link) => {
    expect(previewToken(link)).toBe("gAAAAAB_abc-123%3D%3D");
  });

  it.each([
    ["another route", "/api/proxy/api/other?token=abc"],
    ["another segment before it", "/api/proxy/api/other/desktop-preview?token=abc"],
    ["another origin", "https://evil.example.com/api/proxy/api/desktop-preview?token=abc"],
    ["a protocol-relative link", "//evil.example.com/api/proxy/api/desktop-preview?token=abc"],
    [
      "a second parameter",
      "/api/proxy/api/desktop-preview?token=abc&next=https://evil.example.com",
    ],
    ["an empty token", "/api/proxy/api/desktop-preview?token="],
    ["a raw stream URL", STREAM],
  ])("refuses %s", (_case, link) => {
    expect(previewToken(link)).toBeNull();
  });
});

describe("streamPageURL", () => {
  it("keeps an https noVNC page", () => {
    expect(streamPageURL(STREAM)).toBe(STREAM);
  });

  it.each([
    ["plain http", "http://6080-box.e2b.app/vnc.html"],
    ["another page", "https://6080-box.e2b.app/"],
    ["a script", "javascript:alert(1)"],
    ["not a URL", "not a url"],
  ])("refuses %s", (_case, url) => {
    expect(streamPageURL(url)).toBeNull();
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
  it("allows the stream's own page", () => {
    expect(isViewerNavigation(STREAM, STREAM)).toBe(true);
    expect(isViewerNavigation("https://6080-box.e2b.app/vnc.html", STREAM)).toBe(true);
  });

  it("refuses anything else", () => {
    expect(isViewerNavigation("https://evil.example.com/vnc.html", STREAM)).toBe(false);
    expect(isViewerNavigation("https://6080-box.e2b.app/", STREAM)).toBe(false);
    expect(isViewerNavigation("http://6080-box.e2b.app/vnc.html", STREAM)).toBe(false);
    expect(isViewerNavigation("https://backend.example.com/api/experts", STREAM)).toBe(false);
    expect(isViewerNavigation("javascript:alert(1)", STREAM)).toBe(false);
    expect(isViewerNavigation("not a url", STREAM)).toBe(false);
  });
});

describe("WATCH_STREAM_SCRIPT", () => {
  // Just enough of a page to run the script: <html>'s classes, an observer
  // that reports each change, and the app's message bridge.
  function streamPage(initial: string | null = null) {
    const classes = new Set<string>(initial ? [initial] : []);
    const posted: string[] = [];
    let notify = () => {};
    const root = { classList: { contains: (name: string) => classes.has(name) } };
    const window = {
      MutationObserver: class {
        constructor(callback: () => void) {
          notify = callback;
        }
        observe() {}
      },
      ReactNativeWebView: { postMessage: (data: string) => posted.push(data) },
    };
    new Function("document", "window", "MutationObserver", WATCH_STREAM_SCRIPT)(
      { documentElement: root },
      window,
      window.MutationObserver,
    );
    function show(name: string | null) {
      classes.clear();
      if (name) classes.add(name);
      notify();
    }
    return { posted, show };
  }

  it("reports a stream that ends after it started", () => {
    const page = streamPage();
    page.show("noVNC_connecting");
    page.show("noVNC_connected");
    expect(page.posted).toEqual([]);
    page.show("noVNC_disconnecting");
    page.show(null);
    expect(page.posted).toEqual([STREAM_ENDED_MESSAGE]);
  });

  it("reports a stream that never connects", () => {
    const page = streamPage();
    page.show("noVNC_connecting");
    page.show(null);
    expect(page.posted).toEqual([STREAM_ENDED_MESSAGE]);
  });

  it("reports a stream that was already live when the script arrived", () => {
    const page = streamPage("noVNC_connected");
    page.show(null);
    expect(page.posted).toEqual([STREAM_ENDED_MESSAGE]);
  });

  it("stays quiet before noVNC starts, and while it reconnects", () => {
    const page = streamPage();
    page.show(null);
    page.show("noVNC_connected");
    page.show("noVNC_reconnecting");
    page.show("noVNC_connected");
    expect(page.posted).toEqual([]);
  });
});

describe("computerTitle", () => {
  it("names whose computer it is when known", () => {
    expect(computerTitle("Ada")).toBe("Ada's computer");
    expect(computerTitle(null)).toBe("Live screen");
  });
});
