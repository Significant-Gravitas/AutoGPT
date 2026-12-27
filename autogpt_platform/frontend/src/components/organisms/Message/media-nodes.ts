import { diagramMayLoad, treatMedia } from "@/lib/media-sources";

interface HastNode {
  type: string;
  value?: string;
  tagName?: string;
  properties?: Record<string, unknown>;
  children?: HastNode[];
}

const DIAGRAM = "language-mermaid";

interface Options {
  allowOutside: boolean;
}

// Runs last, on the elements Streamdown is about to draw: an image that may not
// load here becomes a link to it, or its name (`media-sources.ts`). `source`
// offers a `picture` other addresses for its image, so it goes. A diagram that names
// an address shows as its text where only pictures kept here are drawn.
export function rehypeMediaSources(options: Options) {
  return function treatImages(tree: HastNode) {
    treatChildren(tree, options, false);
  };
}

function treatChildren(parent: HastNode, options: Options, inLink: boolean) {
  if (!parent.children) return;
  parent.children = parent.children
    .filter((child) => child.tagName !== "source")
    .map((child) => {
      if (child.tagName === "img") return treatImage(child, options, inLink);
      if (child.tagName === "code" && !options.allowOutside)
        return treatDiagram(child);
      treatChildren(child, options, inLink || child.tagName === "a");
      return child;
    });
}

function treatImage(image: HastNode, options: Options, inLink: boolean) {
  const src = String(image.properties?.src ?? "");
  const treatment = treatMedia(src, options);
  if (treatment === "draw") return image;
  const alt = String(image.properties?.alt ?? "").replace(/^video:/, "");
  if (treatment === "name") return text(alt || "Image");
  // A link can't hold another.
  if (inLink) return text(alt || src);
  return {
    type: "element",
    tagName: "a",
    properties: { href: src },
    children: [text(alt || src)],
  };
}

function treatDiagram(code: HastNode): HastNode {
  const classes = code.properties?.className;
  if (!Array.isArray(classes) || !classes.includes(DIAGRAM)) return code;
  if (!diagramMayLoad(textOf(code))) return code;
  return {
    ...code,
    properties: { ...code.properties, className: ["language-text"] },
  };
}

function textOf(node: HastNode): string {
  return (node.value ?? "") + (node.children ?? []).map(textOf).join("");
}

function text(value: string): HastNode {
  return { type: "text", value };
}
