"use client";

import { Children, isValidElement, type ReactNode } from "react";
import ReactMarkdown, { type Components } from "react-markdown";
import remarkGfm from "remark-gfm";

interface Props {
  text: string;
}

// The text is what a model or a third party wrote and a person is about to
// approve, so this shows what it says and nothing more: no raw HTML (the
// renderer drops it), no image that loads when the card opens, and no link
// whose target the reader can't see.
export function MarkdownText({ text }: Props) {
  return (
    <div
      data-slot="field-value-markdown"
      className="flex flex-col gap-2 [overflow-wrap:anywhere]"
    >
      <ReactMarkdown remarkPlugins={[remarkGfm]} components={COMPONENTS}>
        {text}
      </ReactMarkdown>
    </div>
  );
}

// The words of a node, for telling whether a link's label is its own address.
function plainText(node: ReactNode): string {
  return Children.toArray(node)
    .map((child) => {
      if (typeof child === "string" || typeof child === "number")
        return String(child);
      if (isValidElement<{ children?: ReactNode }>(child))
        return plainText(child.props.children);
      return "";
    })
    .join("");
}

function isWebAddress(href: string | undefined): href is string {
  return /^https?:\/\//i.test(href ?? "");
}

const LINK_CLASS =
  "text-foreground-strong underline underline-offset-2 hover:text-brand";

function Link({ href, children }: { href?: string; children?: ReactNode }) {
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
        className={LINK_CLASS}
      >
        {children}
      </a>
      {showsAddress ? null : (
        <span
          data-slot="field-value-markdown-link-target"
          className="ml-1 text-foreground-tertiary"
        >
          ({href})
        </span>
      )}
    </>
  );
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
  h1: ({ children }) => (
    <p className="font-semibold text-foreground-emphasis">{children}</p>
  ),
  h2: ({ children }) => (
    <p className="font-semibold text-foreground-emphasis">{children}</p>
  ),
  h3: ({ children }) => (
    <p className="font-semibold text-foreground-emphasis">{children}</p>
  ),
  h4: ({ children }) => (
    <p className="font-medium text-foreground-emphasis">{children}</p>
  ),
  h5: ({ children }) => (
    <p className="font-medium text-foreground-emphasis">{children}</p>
  ),
  h6: ({ children }) => (
    <p className="font-medium text-foreground-emphasis">{children}</p>
  ),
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
  ol: ({ children }) => (
    <ol className="ml-5 flex list-decimal flex-col gap-1">{children}</ol>
  ),
  li: ({ children, className }) => (
    <li className={className?.includes("task-list-item") ? "flex gap-2" : ""}>
      {children}
    </li>
  ),
  input: ({ type, checked }) =>
    type === "checkbox" ? (
      <input
        type="checkbox"
        checked={Boolean(checked)}
        disabled
        readOnly
        className="mt-1 size-4 shrink-0"
      />
    ) : null,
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
  code: ({ children, className }) =>
    className?.includes("language-") ? (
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
