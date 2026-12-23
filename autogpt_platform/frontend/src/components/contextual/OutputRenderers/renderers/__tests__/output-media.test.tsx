import { KnownPicturesOnly } from "@/components/molecules/ExpertAvatar/KnownPicturesOnly";
import { render } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import type { OutputRenderer } from "../../types";
import { audioRenderer } from "../AudioRenderer";
import { imageRenderer } from "../ImageRenderer";
import { markdownRenderer } from "../MarkdownRenderer";
import { videoRenderer } from "../VideoRenderer";
import { workspaceFileRenderer } from "../WorkspaceFileRenderer";

const MEDIA = "img, video, audio, source, iframe";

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

  it("is drawn from another site, and linked on a shared page", () => {
    const own = show(renderer, write(outside), false);
    expect(own.querySelector(MEDIA)).not.toBeNull();

    const shared = show(renderer, write(outside), true);
    expect(shared.querySelector(MEDIA)).toBeNull();
    expect(shared.querySelector("a")?.getAttribute("href")).toBe(outside);
  });

  it("isn't drawn from another address here", () => {
    const here = `${window.location.origin}/anything${ending}`;
    const container = show(renderer, write(here), false);
    expect(container.querySelector(MEDIA)).toBeNull();
  });
});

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
