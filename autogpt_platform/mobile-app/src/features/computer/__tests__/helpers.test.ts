import {
  computerTitle,
  desktopStreamLink,
  previewURL,
  STREAM_ENDED_MESSAGE,
  viewerNavigation,
  WATCH_STREAM_SCRIPT,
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
    [
      "a second parameter",
      "/api/proxy/api/desktop-preview?token=abc&next=https://evil.example.com",
    ],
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

describe("viewerNavigation", () => {
  const STREAM = "https://6080-box.e2b.app/vnc.html?autoconnect=true";
  const STREAM_ORIGIN = "https://6080-box.e2b.app";

  it("allows the preview route and the stream page it redirects to", () => {
    expect(viewerNavigation(START, START, null)).toEqual({ isAllowed: true, streamOrigin: null });
    expect(viewerNavigation(STREAM, START, null)).toEqual({
      isAllowed: true,
      streamOrigin: STREAM_ORIGIN,
    });
  });

  it("keeps to the stream's origin once it has redirected there", () => {
    expect(viewerNavigation(STREAM, START, STREAM_ORIGIN).isAllowed).toBe(true);
    expect(viewerNavigation(START, START, STREAM_ORIGIN).isAllowed).toBe(true);
    expect(viewerNavigation("https://evil.example.com/vnc.html", START, STREAM_ORIGIN)).toEqual({
      isAllowed: false,
      streamOrigin: STREAM_ORIGIN,
    });
  });

  it("refuses anything else", () => {
    expect(viewerNavigation("https://evil.example.com/", START, null).isAllowed).toBe(false);
    expect(viewerNavigation("http://6080-box.e2b.app/vnc.html", START, null).isAllowed).toBe(false);
    expect(viewerNavigation(`${API}/api/experts`, START, null).isAllowed).toBe(false);
    expect(viewerNavigation("javascript:alert(1)", START, null).isAllowed).toBe(false);
    expect(viewerNavigation("not a url", START, null).isAllowed).toBe(false);
  });

  it("never lets a refused page set the stream's origin", () => {
    expect(viewerNavigation("https://evil.example.com/", START, null).streamOrigin).toBeNull();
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
