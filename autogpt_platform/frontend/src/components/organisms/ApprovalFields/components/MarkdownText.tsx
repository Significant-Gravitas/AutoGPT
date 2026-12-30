"use client";

import { Children, isValidElement, memo, type ReactNode, useId } from "react";
import ReactMarkdown, { type Components } from "react-markdown";
import remarkGfm from "remark-gfm";
import { ErrorBoundary } from "@/components/molecules/ErrorBoundary/ErrorBoundary";

interface Props {
  text: string;
}

// The text is what a model or a third party wrote and a person is about to
// approve, so this shows what it says and nothing more: no raw HTML (the
// renderer shows it as text), no image that loads when the card opens, and no
// link whose target the reader can't see. Text the renderer fails on (quotes
// nested deep enough to run out of stack) shows as written instead. Memoized:
// parsing a long field is slow, and folding or unfolding it changes nothing
// here.
export const MarkdownText = memo(function MarkdownText({ text }: Props) {
  return (
    <div
      data-slot="field-value-markdown"
      className="flex flex-col gap-2 [overflow-wrap:anywhere]"
    >
      <ErrorBoundary
        context="approval-field-markdown"
        fallback={<p className="whitespace-pre-wrap">{text}</p>}
      >
        <ReactMarkdown
          // hidesTextWhenRendered parses as this does; a plugin added here
          // must be added there too.
          remarkPlugins={[remarkGfm]}
          components={COMPONENTS}
          urlTransform={keepUrl}
        >
          {text}
        </ReactMarkdown>
      </ErrorBoundary>
    </div>
  );
});

// Addresses reach the link and image below as written, so one that can't open
// still shows where it points; by default the renderer blanks any scheme it
// doesn't trust (javascript:, ssh:, data:) first.
function keepUrl(url: string) {
  return url;
}

// The words of a node, for telling whether a link's label is its own address.
function plainText(node: ReactNode): string {
  return Children.toArray(node)
    .map((child) =>
      isValidElement<{ children?: ReactNode }>(child)
        ? plainText(child.props.children)
        : String(child),
    )
    .join("");
}

function isWebAddress(href: string | undefined): href is string {
  return /^https?:\/\//i.test(href ?? "");
}

const LINK_CLASS =
  "text-foreground-strong underline underline-offset-2 hover:text-brand";

function Link({ href, children }: { href?: string; children?: ReactNode }) {
  const targetID = useId();
  // A link that isn't a web address (mailto:, a script, a relative path)
  // shows its words and where it points, and goes nowhere.
  if (!isWebAddress(href)) {
    return (
      <span data-slot="field-value-markdown-link-off">
        {children}
        {href ? ` (${href})` : null}
      </span>
    );
  }
  const label = plainText(children).trim();
  const showsAddress = label === href || label === href.replace(/\/$/, "");
  return (
    <>
      <a
        href={href}
        target="_blank"
        rel="noopener noreferrer nofollow"
        // A screen reader moving from link to link hears where it goes too.
        aria-describedby={showsAddress ? undefined : targetID}
        className={LINK_CLASS}
      >
        {children}
      </a>
      {showsAddress ? null : (
        <span
          id={targetID}
          data-slot="field-value-markdown-link-target"
          className="ml-1 text-foreground-tertiary"
        >
          ({href})
        </span>
      )}
    </>
  );
}

function Heading({ children }: { children?: ReactNode }) {
  return <p className="font-semibold text-foreground-emphasis">{children}</p>;
}

function MinorHeading({ children }: { children?: ReactNode }) {
  return <p className="font-medium text-foreground-emphasis">{children}</p>;
}

const COMPONENTS: Components = {
  a: ({ href, children }) => <Link href={href}>{children}</Link>,
  // Never an <img>: the picture would be fetched from whatever host the text
  // names, as soon as the card is open.
  img: ({ src, alt }) => (
    <span
      data-slot="field-value-markdown-image"
      className="text-foreground-tertiary"
    >
      [image{alt ? `: ${alt}` : ""}]{src ? ` (${src})` : ""}
    </span>
  ),
  h1: Heading,
  h2: Heading,
  h3: Heading,
  h4: MinorHeading,
  h5: MinorHeading,
  h6: MinorHeading,
  p: ({ children }) => <p>{children}</p>,
  ul: ({ children, className }) => (
    <ul
      className={
        className?.includes("contains-task-list")
          ? "flex flex-col gap-1"
          : "ml-5 flex list-disc flex-col gap-1"
      }
    >
      {children}
    </ul>
  ),
  // A list that starts at 5 keeps its 5.
  ol: ({ children, start }) => (
    <ol start={start} className="ml-5 flex list-decimal flex-col gap-1">
      {children}
    </ol>
  ),
  li: ({ children, className }) => (
    <li className={className?.includes("task-list-item") ? "flex gap-2" : ""}>
      {children}
    </li>
  ),
  // Only a task list item has an input: its checkbox, which can't be changed
  // here.
  input: ({ checked }) => (
    <input
      type="checkbox"
      checked={Boolean(checked)}
      disabled
      readOnly
      className="mt-1 size-4 shrink-0"
    />
  ),
  blockquote: ({ children }) => (
    <blockquote className="border-l-2 border-border-strong pl-3 text-foreground-secondary">
      {children}
    </blockquote>
  ),
  pre: ({ children }) => (
    <pre
      translate="no"
      className="overflow-x-auto rounded-lg bg-surface-inverse-hover px-3 py-2 font-mono text-body-sm leading-5 text-foreground-inverse"
    >
      {children}
    </pre>
  ),
  // A code block's text ends in a line break, which inline code never has;
  // the <pre> around a block gives it its look.
  code: ({ children, className }) =>
    String(children).endsWith("\n") ? (
      <code className={className}>{children}</code>
    ) : (
      <code
        translate="no"
        className="rounded bg-surface-hover px-1 py-0.5 font-mono text-body-sm text-foreground-emphasis"
      >
        {children}
      </code>
    ),
  table: ({ children }) => (
    <div className="overflow-x-auto">
      <table className="min-w-full border-collapse text-left">{children}</table>
    </div>
  ),
  th: ({ children }) => (
    <th className="border border-border-base px-2 py-1 font-semibold">
      {children}
    </th>
  ),
  td: ({ children }) => (
    <td className="border border-border-base px-2 py-1">{children}</td>
  ),
  hr: () => <hr className="border-border-base" />,
  del: ({ children }) => (
    <del className="text-foreground-tertiary">{children}</del>
  ),
};
