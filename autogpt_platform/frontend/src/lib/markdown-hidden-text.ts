import { fromMarkdown } from "mdast-util-from-markdown";
import { gfmFromMarkdown } from "mdast-util-gfm";
import { gfm } from "micromark-extension-gfm";

interface MarkdownNode {
  type: string;
  children?: MarkdownNode[];
  title?: string | null;
  lang?: string | null;
  meta?: string | null;
  align?: unknown[] | null;
  ordered?: boolean | null;
  start?: number | null;
  checked?: boolean | null;
  position?: { start: { offset?: number } };
}

// A code block's language shows only as a class on its code. A language name
// there costs nothing, but anything else (an address, say) would be text the
// rendering hides, so only these names keep a code block formatted.
const LANGUAGES = new Set([
  "bash",
  "c",
  "cpp",
  "cs",
  "csharp",
  "css",
  "csv",
  "diff",
  "dockerfile",
  "go",
  "graphql",
  "html",
  "ini",
  "java",
  "javascript",
  "js",
  "json",
  "jsonc",
  "jsx",
  "kotlin",
  "markdown",
  "md",
  "php",
  "plaintext",
  "powershell",
  "ps1",
  "py",
  "python",
  "rb",
  "ruby",
  "rs",
  "rust",
  "scss",
  "sh",
  "shell",
  "sql",
  "swift",
  "text",
  "toml",
  "ts",
  "tsx",
  "txt",
  "typescript",
  "xml",
  "yaml",
  "yml",
  "zsh",
]);

// A card asks each time it draws, folding and unfolding a field included, and
// parsing a long field takes tens of milliseconds, so the last few answers
// are kept.
const recentAnswers = new Map<string, boolean>();
const RECENT_ANSWERS = 16;

// Whether rendering `text` as markdown would show less than all of it. Text
// someone is asked to approve must show all of itself, so such text stays
// plain there. It reads the tree MarkdownText renders, parsed as remark-gfm
// parses it, so what sits in a quote, a list or a table counts too.
export function hidesTextWhenRendered(text: string): boolean {
  const known = recentAnswers.get(text);
  if (known !== undefined) return known;
  const hides = checkHidesText(text);
  recentAnswers.set(text, hides);
  for (const oldest of recentAnswers.keys()) {
    if (recentAnswers.size <= RECENT_ANSWERS) break;
    recentAnswers.delete(oldest);
  }
  return hides;
}

function checkHidesText(text: string): boolean {
  if (!mayHideText(text)) return false;
  try {
    const tree: MarkdownNode = fromMarkdown(text, {
      extensions: [gfm()],
      mdastExtensions: [gfmFromMarkdown()],
    });
    return someNodeHidesText(tree, text);
  } catch {
    // Nesting too deep for the parser: what its rendering shows is unknown.
    return true;
  }
}

// What the rendering drops: a link reference or footnote definition (shown
// nowhere, or only where it is referenced), a link's or image's title (a
// tooltip at most), a code block's words after its language or anything in
// place of a language, the cells of a table row past its header's count, and
// the numbers of an ordered list's items: those it numbers otherwise, and
// all of a checklist's, whose items show a checkbox in place of a number.
function hidesItself(node: MarkdownNode, text: string): boolean {
  switch (node.type) {
    case "list":
      return (
        Boolean(node.ordered) &&
        (renumbersItems(node, text) ||
          (node.children ?? []).some(
            (item) => typeof item.checked === "boolean",
          ))
      );
    case "definition":
    case "footnoteDefinition":
      return true;
    case "link":
    case "image":
      return Boolean(node.title);
    case "code":
      return (
        Boolean(node.meta) ||
        (!!node.lang && !LANGUAGES.has(node.lang.toLowerCase()))
      );
    case "table": {
      const width = node.align?.length ?? 0;
      return (node.children ?? []).some(
        (row) => (row.children?.length ?? 0) > width,
      );
    }
    default:
      return false;
  }
}

// An ordered list shows its first number and counts up from it, whatever its
// later items were numbered: "5." then "9." shows as 5 and 6.
function renumbersItems(list: MarkdownNode, text: string): boolean {
  const first = list.start ?? 1;
  return (list.children ?? []).some((item, index) => {
    const offset = item.position?.start.offset;
    if (offset === undefined) return true;
    const marker = /^[\t ]*(\d+)[.)]/.exec(text.slice(offset, offset + 32));
    return marker?.[1] !== String(first + index);
  });
}

function someNodeHidesText(tree: MarkdownNode, text: string): boolean {
  const pending = [tree];
  for (let node = pending.pop(); node; node = pending.pop()) {
    if (hidesItself(node, text)) return true;
    for (const child of node.children ?? []) pending.push(child);
  }
  return false;
}

// Each of those needs syntax a quick search finds: a definition has `]:`, a
// title follows `](`, a code block opens with a fence, an ordered list item
// starts a line with a number, and a row wider than its header can have more
// cells than a delimiter row above it. Text with none of them isn't parsed:
// the parser's time grows with the square of a table's rows.
function mayHideText(text: string): boolean {
  return (
    /\]:|\]\(|```|~~~/.test(text) ||
    /^[\t >*+-]*\d+[.)](?:[\t \r]|$)/m.test(text) ||
    mayHaveWideRow(text)
  );
}

function mayHaveWideRow(text: string): boolean {
  let narrowest = Infinity;
  for (const line of text.split(/\r\n|\r|\n/)) {
    const cells = cellsAtMost(line);
    if (cells > narrowest) return true;
    // A delimiter row needs no pipe of its own: "| a |" over ":-" is a table.
    if (/^[\t >|:-]+$/.test(line) && line.includes("-")) {
      narrowest = Math.min(narrowest, cells);
    }
  }
  return false;
}

// The most cells a table row on this line can have, all of a delimiter row's:
// one more than its pipes, less a pipe that opens it (after the `>` and indent
// of a quote or list) and one that closes it. Only spaces and tabs count as
// space there; a cell holding a no-break space is a cell.
function cellsAtMost(line: string): number {
  return (
    line.split("|").length -
    Number(/^[\t >]*\|/.test(line)) -
    Number(/\|[\t ]*$/.test(line))
  );
}
