import { KnownPicturesOnly } from "@/providers/known-pictures/known-pictures";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import { OutputMedia } from "../../components/OutputMedia";
import type { OutputRenderer } from "../../types";
import { audioRenderer } from "../AudioRenderer";
import { imageRenderer } from "../ImageRenderer";
import { markdownRenderer } from "../MarkdownRenderer";
import { videoRenderer } from "../VideoRenderer";
import { workspaceFileRenderer } from "../WorkspaceFileRenderer";

const MEDIA = "img, video, audio, source, iframe";

afterEach(cleanup);

function show(renderer: OutputRenderer, value: string, shared: boolean) {
  const output = <>{renderer.render(value)}</>;
  return render(
    shared ? <KnownPicturesOnly>{output}</KnownPicturesOnly> : output,
  ).container;
}

describe.each([
  ["a picture", imageRenderer, (url: string) => url, ".png"],
  ["a video", videoRenderer, (url: string) => url, ".mp4"],
  ["a sound", audioRenderer, (url: string) => url, ".mp3"],
  ["a picture in text", markdownRenderer, (url: string) => `![a](${url})`, ""],
  [
    "a video in text",
    markdownRenderer,
    (url: string) => `![a](${url})`,
    ".mp4",
  ],
] as const)("%s in an output", (_name, renderer, write, ending) => {
  const outside = `https://media.example/a${ending}`;

  it("is drawn from another site, and on a shared page a link that asks first", () => {
    const own = show(renderer, write(outside), false);
    expect(own.querySelector(MEDIA)).not.toBeNull();

    const shared = show(renderer, write(outside), true);
    expect(shared.querySelector(MEDIA)).toBeNull();
    expect(shared.textContent).not.toContain(outside);
    const link = shared.querySelector('button[aria-haspopup="dialog"]');
    if (!link) throw new Error("No link that asks first");
    fireEvent.click(link);
    expect(screen.getByRole("dialog").textContent).toContain(outside);
  });

  it("isn't drawn from another address here", () => {
    const here = `${window.location.origin}/anything${ending}`;
    const container = show(renderer, write(here), false);
    expect(container.querySelector(MEDIA)).toBeNull();
    expect(container.textContent).not.toContain("anything");
  });
});

it("a picture inside a link in text is its name on a shared page", () => {
  const container = show(
    markdownRenderer,
    "[![a](https://media.example/a.png)](https://site.example/)",
    true,
  );
  expect(container.querySelector(MEDIA)).toBeNull();
  expect(container.querySelector("button")).toBeNull();
  expect(container.querySelector("a")?.textContent).toBe("a");
});

it("a video with no name inside a link in text is called one", () => {
  const container = show(
    markdownRenderer,
    "[![](https://media.example/a.mp4)](https://site.example/)",
    true,
  );
  expect(container.querySelector("a")?.textContent).toBe("Video");
});

it.each(["\t", "\n", "\r"])(
  "an address that only looks like a path here asks first too: %j",
  (dropped) => {
    const src = `/${dropped}/media.example/a.mp3`;
    render(
      <KnownPicturesOnly>
        <OutputMedia src={src} kind="audio">
          <audio src={src} />
        </OutputMedia>
      </KnownPicturesOnly>,
    );
    const link = screen.getByRole("button", { name: "Audio" });
    expect(link.getAttribute("aria-haspopup")).toBe("dialog");
    expect(screen.queryByRole("link")).toBeNull();
  },
);

it("a workspace file's address holds nothing but its id", () => {
  const container = show(
    workspaceFileRenderer,
    "workspace://../../../anything?x=1#image/png",
    true,
  );
  expect(container.querySelector("img")?.getAttribute("src")).toBe(
    "/api/proxy/api/workspace/files/..%2F..%2F..%2Fanything%3Fx%3D1/download",
  );
});
