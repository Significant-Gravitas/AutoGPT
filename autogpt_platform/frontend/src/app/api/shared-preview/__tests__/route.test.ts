import { runInNewContext } from "node:vm";
import { describe, expect, it, vi } from "vitest";
import { READY } from "@/lib/share/preview-page";
import { GET } from "../route";

const SITE = "https://app.example.com";

type Listener = (event: {
  source: unknown;
  origin: string;
  data: unknown;
}) => void;

// Runs the page's own script, framed by *parent* or opened by its address.
async function openPage({ isFramed }: { isFramed: boolean }) {
  const page = new DOMParser().parseFromString(await GET().text(), "text/html");
  const [script] = Array.from(page.scripts, ({ text }) => text);
  const listeners = new Set<Listener>();
  const parent = { postMessage: vi.fn() };
  const document = { open: vi.fn(), write: vi.fn(), close: vi.fn() };
  const window: Record<string, unknown> = {
    location: { origin: SITE },
    addEventListener: (_: string, listener: Listener) =>
      listeners.add(listener),
    removeEventListener: (_: string, listener: Listener) =>
      listeners.delete(listener),
  };
  window.parent = isFramed ? parent : window;
  runInNewContext(script, { window, document });
  function receive(event: Parameters<Listener>[0]) {
    [...listeners].forEach((listener) => listener(event));
  }
  return { parent, document, receive };
}

describe("the page a shared preview loads in", () => {
  it("has an origin of its own and may be framed only by this site", () => {
    const response = GET();

    expect(response.headers.get("content-security-policy")).toBe(
      "sandbox allow-scripts; frame-ancestors 'self'",
    );
  });

  it("takes its content from the page that frames it, once", async () => {
    const { parent, document, receive } = await openPage({ isFramed: true });
    expect(parent.postMessage).toHaveBeenCalledWith(READY, SITE);

    const event = { source: parent, origin: SITE };
    receive({ ...event, data: { html: "<h1>First</h1>" } });
    receive({ ...event, data: { html: "<h1>Second</h1>" } });

    expect(document.write.mock.calls).toEqual([["<h1>First</h1>"]]);
  });

  it("takes nothing from anyone else", async () => {
    const { parent, document, receive } = await openPage({ isFramed: true });
    const data = { html: "<h1>Hi</h1>" };

    receive({ source: {}, origin: SITE, data });
    receive({ source: parent, origin: "https://other.example", data });
    receive({ source: parent, origin: "null", data });
    receive({ source: parent, origin: SITE, data: "<h1>Hi</h1>" });

    expect(document.write).not.toHaveBeenCalled();
  });

  it("stays empty when someone opens its address", async () => {
    const { parent, document, receive } = await openPage({ isFramed: false });
    receive({ source: parent, origin: SITE, data: { html: "<h1>Hi</h1>" } });

    expect(parent.postMessage).not.toHaveBeenCalled();
    expect(document.write).not.toHaveBeenCalled();
  });
});
