"use client";

import { ButtonGroup } from "./components/ButtonGroup";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/atoms/Tooltip/BaseTooltip";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { MapAwarePre } from "@/components/contextual/MapEmbed/MapAwarePre";
import { cn } from "@/lib/utils";
import { cjk } from "@streamdown/cjk";
import { code } from "@/lib/streamdown-code-plugin";
import { createMathPlugin, type MathPlugin } from "@streamdown/math";
import { escapeLiteralDollars } from "@/lib/markdown-math";
import { mermaid } from "@/lib/streamdown-mermaid-plugin";
import rehypeKatex from "rehype-katex";
import type { UIMessage } from "ai";
import { ArrowLeft01Icon, ArrowRight01Icon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import type {
  ButtonHTMLAttributes,
  ComponentProps,
  HTMLAttributes,
  ReactElement,
} from "react";
import { createContext, memo, useContext, useEffect, useState } from "react";
import { useReadEveryRender } from "@/hooks/useReadEveryRender";
import { defaultSchema } from "hast-util-sanitize";
import {
  defaultRehypePlugins,
  defaultRemarkPlugins,
  parseMarkdownIntoBlocks,
  Streamdown,
} from "streamdown";
import { remarkAppLinks } from "./app-links";
import { MessageLink } from "./components/MessageLink/MessageLink";
import { rehypeLiteralTags } from "./literal-tags";
import { rehypeStreamReveal, STREAMING_CLASS } from "./stream-reveal";
import { useContentRevision } from "./content-revision";
import {
  createComponentsMerger,
  type StreamdownComponents,
} from "./streamdown-components";

// How a message comes in: `rise` fades it up from just below.
const MESSAGE_ENTRANCES = {
  rise: "duration-300 animate-in fade-in fill-mode-both slide-in-from-bottom-2",
} as const;

export type MessageProps = HTMLAttributes<HTMLDivElement> & {
  from: UIMessage["role"];
  entrance?: keyof typeof MESSAGE_ENTRANCES;
};

const MessageRoleContext = createContext<MessageProps["from"]>("assistant");

export const Message = ({
  className,
  from,
  entrance,
  ...props
}: MessageProps) => (
  <MessageRoleContext value={from}>
    <div
      className={cn(
        "group flex w-full max-w-[95%] flex-col gap-2",
        // oxlint-disable-next-line design-system/no-unknown-classes -- is-user and is-assistant are markers the group-[.is-*] variants below match
        from === "user" ? "is-user ml-auto justify-end" : "is-assistant",
        entrance && MESSAGE_ENTRANCES[entrance],
        className,
      )}
      {...props}
    />
  </MessageRoleContext>
);

// The transcript's type: `large` in a full-page chat, `compact` in a chat
// in a side panel.
const MESSAGE_CONTENT_SIZES = {
  large: "text-body-lg leading-relaxed",
  compact: "text-body leading-6",
} as const;

export type MessageContentProps = HTMLAttributes<HTMLDivElement> & {
  size?: keyof typeof MESSAGE_CONTENT_SIZES;
};

export const MessageContent = ({
  children,
  className,
  size,
  ...props
}: MessageContentProps) => (
  <div
    className={cn(
      "flex w-full max-w-full min-w-0 flex-col gap-2 overflow-hidden text-body leading-5",
      "group-[.is-user]:w-fit",
      "group-[.is-user]:ml-auto group-[.is-user]:rounded-lg group-[.is-user]:bg-surface-hover group-[.is-user]:px-4 group-[.is-user]:py-3 group-[.is-user]:text-foreground-base",
      "group-[.is-assistant]:text-foreground-base",
      size && MESSAGE_CONTENT_SIZES[size],
      className,
    )}
    {...props}
  >
    {children}
  </div>
);

// `hover`: hidden until the message is hovered or an action takes focus,
// and always shown on a device that cannot hover.
const MESSAGE_ACTIONS_REVEALS = {
  hover:
    "opacity-0 transition-opacity focus-within:opacity-100 group-hover:opacity-100 [@media(hover:none)]:opacity-100",
} as const;

export type MessageActionsProps = ComponentProps<"div"> & {
  reveal?: keyof typeof MESSAGE_ACTIONS_REVEALS;
};

export const MessageActions = ({
  className,
  children,
  reveal,
  ...props
}: MessageActionsProps) => (
  <div
    className={cn(
      "flex items-center gap-1",
      reveal && MESSAGE_ACTIONS_REVEALS[reveal],
      className,
    )}
    {...props}
  >
    {children}
  </div>
);

// Callers name the compact ghost icon look of the deleted ui/button by its old
// names; these maps keep that API.
const MESSAGE_ACTION_VARIANT = { ghost: "compact-ghost" } as const;
const MESSAGE_ACTION_SIZE = { "icon-sm": "compact-icon-sm" } as const;

export type MessageActionProps = ButtonHTMLAttributes<HTMLButtonElement> & {
  tooltip?: string;
  label?: string;
  variant?: keyof typeof MESSAGE_ACTION_VARIANT;
  size?: keyof typeof MESSAGE_ACTION_SIZE;
};

export const MessageAction = ({
  tooltip,
  children,
  label,
  variant = "ghost",
  size = "icon-sm",
  className,
  ...props
}: MessageActionProps) => {
  const button = (
    <Button
      size={MESSAGE_ACTION_SIZE[size]}
      type="button"
      variant={MESSAGE_ACTION_VARIANT[variant]}
      // A finger needs a bigger target than the 32px icon box.
      className={cn("[@media(pointer:coarse)]:size-10", className)}
      {...props}
    >
      {children}
      <span className="sr-only">{label || tooltip}</span>
    </Button>
  );

  if (tooltip) {
    return (
      <Tooltip>
        <TooltipTrigger asChild>{button}</TooltipTrigger>
        <TooltipContent>{tooltip}</TooltipContent>
      </Tooltip>
    );
  }

  return button;
};

interface MessageBranchContextType {
  currentBranch: number;
  totalBranches: number;
  goToPrevious: () => void;
  goToNext: () => void;
  branches: ReactElement[];
  setBranches: (branches: ReactElement[]) => void;
}

const MessageBranchContext = createContext<MessageBranchContextType | null>(
  null,
);

const useMessageBranch = () => {
  const context = useContext(MessageBranchContext);

  if (!context) {
    throw new Error("MessageBranch components must be used within");
  }

  return context;
};

export type MessageBranchProps = HTMLAttributes<HTMLDivElement> & {
  defaultBranch?: number;
  onBranchChange?: (branchIndex: number) => void;
};

export const MessageBranch = ({
  defaultBranch = 0,
  onBranchChange,
  className,
  ...props
}: MessageBranchProps) => {
  const [currentBranch, setCurrentBranch] = useState(defaultBranch);
  const [branches, setBranches] = useState<ReactElement[]>([]);

  const handleBranchChange = (newBranch: number) => {
    setCurrentBranch(newBranch);
    onBranchChange?.(newBranch);
  };

  const goToPrevious = () => {
    const newBranch =
      currentBranch > 0 ? currentBranch - 1 : branches.length - 1;
    handleBranchChange(newBranch);
  };

  const goToNext = () => {
    const newBranch =
      currentBranch < branches.length - 1 ? currentBranch + 1 : 0;
    handleBranchChange(newBranch);
  };

  const contextValue: MessageBranchContextType = {
    currentBranch,
    totalBranches: branches.length,
    goToPrevious,
    goToNext,
    branches,
    setBranches,
  };

  return (
    <MessageBranchContext.Provider value={contextValue}>
      <div
        className={cn("grid w-full gap-2 [&>div]:pb-0", className)}
        {...props}
      />
    </MessageBranchContext.Provider>
  );
};

export type MessageBranchContentProps = HTMLAttributes<HTMLDivElement>;

export const MessageBranchContent = ({
  children,
  ...props
}: MessageBranchContentProps) => {
  const { currentBranch, setBranches, branches } = useMessageBranch();
  const childrenArray = Array.isArray(children) ? children : [children];

  // Use useEffect to update branches when they change
  useEffect(() => {
    if (branches.length !== childrenArray.length) {
      setBranches(childrenArray);
    }
  }, [childrenArray, branches, setBranches]);

  return childrenArray.map((branch, index) => (
    <div
      className={cn(
        "grid gap-2 overflow-hidden [&>div]:pb-0",
        index === currentBranch ? "block" : "hidden",
      )}
      key={branch.key}
      {...props}
    >
      {branch}
    </div>
  ));
};

export type MessageBranchSelectorProps = HTMLAttributes<HTMLDivElement> & {
  from: UIMessage["role"];
};

export const MessageBranchSelector = ({
  className,
  from: _from,
  ...props
}: MessageBranchSelectorProps) => {
  const { totalBranches } = useMessageBranch();

  // Don't render if there's only one branch
  if (totalBranches <= 1) {
    return null;
  }

  return (
    <ButtonGroup
      className={cn(
        "[&>*:not(:first-child)]:rounded-l-md [&>*:not(:last-child)]:rounded-r-md",
        className,
      )}
      orientation="horizontal"
      {...props}
    />
  );
};

export type MessageBranchPreviousProps =
  ButtonHTMLAttributes<HTMLButtonElement>;

export const MessageBranchPrevious = ({
  children,
  ...props
}: MessageBranchPreviousProps) => {
  const { goToPrevious, totalBranches } = useMessageBranch();

  return (
    <Button
      aria-label="Previous branch"
      disabled={totalBranches <= 1}
      onClick={goToPrevious}
      size="compact-icon-sm"
      type="button"
      variant="compact-ghost"
      {...props}
    >
      {children ?? <Icon aria-hidden icon={ArrowLeft01Icon} size={14} />}
    </Button>
  );
};

export type MessageBranchNextProps = ButtonHTMLAttributes<HTMLButtonElement>;

export const MessageBranchNext = ({
  children,
  ...props
}: MessageBranchNextProps) => {
  const { goToNext, totalBranches } = useMessageBranch();

  return (
    <Button
      aria-label="Next branch"
      disabled={totalBranches <= 1}
      onClick={goToNext}
      size="compact-icon-sm"
      type="button"
      variant="compact-ghost"
      {...props}
    >
      {children ?? <Icon aria-hidden icon={ArrowRight01Icon} size={14} />}
    </Button>
  );
};

export type MessageBranchPageProps = HTMLAttributes<HTMLSpanElement>;

export const MessageBranchPage = ({
  className,
  ...props
}: MessageBranchPageProps) => {
  const { currentBranch, totalBranches } = useMessageBranch();

  return (
    <div className={cn("flex items-center px-4", className)} {...props}>
      <Text variant="body" weight="medium" leading="5" tone="muted" as="span">
        {currentBranch + 1} of {totalBranches}
      </Text>
    </div>
  );
};

export type MessageResponseProps = ComponentProps<typeof Streamdown> & {
  /** The reply is still arriving: new words fade in behind a caret. */
  isStreaming?: boolean;
};

// Single-dollar math is off by default in @streamdown/math, so "$x^2$" reached the
// reader raw; escapeLiteralDollars keeps prices and shell text out of its formulas.
// KaTeX renders text real LaTeX would reject, such as Bengali in a formula, but
// its default strict mode console.warns each time, and console capture filed
// every warning as a Sentry issue (BUILDER-94S). The plugin has no option for
// strict mode, so its rehype step is rebuilt with it off.
const math: MathPlugin = {
  ...createMathPlugin({ singleDollarTextMath: true }),
  rehypePlugin: [
    rehypeKatex,
    { errorColor: "var(--color-foreground-tertiary)", strict: "ignore" },
  ],
};

// Streamdown renders each block on its own, so each is escaped on its own, and a
// streamed reply re-parses only the block still growing.
const ESCAPED_BLOCKS = new Map<string, string>();
const ESCAPED_BLOCKS_LIMIT = 500;

function parseEscapedBlocks(markdown: string): string[] {
  return parseMarkdownIntoBlocks(markdown).map(escapeBlock);
}

function escapeBlock(block: string): string {
  const cached = ESCAPED_BLOCKS.get(block);
  if (cached !== undefined) {
    // Re-inserting keeps the blocks in use last in line for eviction.
    ESCAPED_BLOCKS.delete(block);
    ESCAPED_BLOCKS.set(block, cached);
    return cached;
  }
  const escaped = escapeLiteralDollars(block);
  if (ESCAPED_BLOCKS.size >= ESCAPED_BLOCKS_LIMIT) {
    ESCAPED_BLOCKS.delete(ESCAPED_BLOCKS.keys().next().value!);
  }
  ESCAPED_BLOCKS.set(block, escaped);
  return escaped;
}

// Streamdown re-parses every block of a message when the identity of a
// component in `components` changes, and React remounts any element whose
// component type changes, so everything handed to Streamdown is built once.
function MessageTable({ children, ...tableProps }: ComponentProps<"table">) {
  // Tables can be wider than the chat column (long URLs, many columns).
  // Wrap in an overflow-x-auto div so the page never grows past the
  // chat container — the table scrolls internally instead.
  return (
    <div className="my-4 max-w-full overflow-x-auto rounded-xl border border-border-base bg-surface shadow-message-table">
      <table {...tableProps}>{children}</table>
    </div>
  );
}

const STREAMDOWN_PLUGINS = { code, mermaid, math, cjk };

// Streamdown memoises every block on the identity of this list, so it is built
// once here.
const REMARK_PLUGINS = [...Object.values(defaultRemarkPlugins), remarkAppLinks];

// Server-only tags CommonMark reads as HTML (the rest carry an underscore, which
// already keeps them text) are dropped by the sanitiser; the text inside them shows.
const SERVER_ONLY_TAGS = ["routines", "thinking"];

// The user's bubble shows any tag they typed; Otto's keeps every element the
// sanitiser keeps. Streamdown's own raw, sanitise and harden steps run after.
const USER_REHYPE_PLUGINS: MessageResponseProps["rehypePlugins"] = [
  [rehypeLiteralTags, { keep: SERVER_ONLY_TAGS }],
  ...Object.values(defaultRehypePlugins),
];
const REPLY_REHYPE_PLUGINS: MessageResponseProps["rehypePlugins"] = [
  [
    rehypeLiteralTags,
    { keep: [...(defaultSchema.tagNames ?? []), ...SERVER_ONLY_TAGS] },
  ],
  ...Object.values(defaultRehypePlugins),
];
const STREAMING_REPLY_REHYPE_PLUGINS: MessageResponseProps["rehypePlugins"] = [
  ...(REPLY_REHYPE_PLUGINS ?? []),
  rehypeStreamReveal,
];

function rehypePluginsFor(from: MessageProps["from"], isStreaming: boolean) {
  if (from === "user") return USER_REHYPE_PLUGINS;
  return isStreaming ? STREAMING_REPLY_REHYPE_PLUGINS : REPLY_REHYPE_PLUGINS;
}

// MessageLink asks before leaving the site itself; Streamdown's own check
// would draw every link as a button without an href.
const LINK_SAFETY = { enabled: false };

const DEFAULT_COMPONENTS: StreamdownComponents = {
  table: MessageTable,
  pre: MapAwarePre,
  a: MessageLink,
};

// A caller may replace any default but the link, which keeps the dialog in
// front of every link to another site.
const mergeDefaultComponents = createComponentsMerger((components) => ({
  ...DEFAULT_COMPONENTS,
  ...components,
  a: MessageLink,
}));

function withDefaultComponents(components: StreamdownComponents | undefined) {
  return components ? mergeDefaultComponents(components) : DEFAULT_COMPONENTS;
}

// memo-boundary: one per text part of every transcript row, and also
// rendered from folders the compiler does not cover (the work output sheet).
export const MessageResponse = memo(function MessageResponse({
  className,
  children,
  components,
  isStreaming = false,
  ...props
}: MessageResponseProps) {
  // Merged on every render, as a plain call would be: the merger itself keeps
  // the result stable, and spots an entry the caller replaced in place, which
  // a result cached on `components` would miss.
  const mergedComponents = useReadEveryRender(() =>
    withDefaultComponents(components),
  );
  const from = useContext(MessageRoleContext);
  const revision = useContentRevision(
    typeof children === "string" ? children : "",
  );
  return (
    <Streamdown
      key={revision}
      className={cn(
        "size-full [&_pre]:!bg-surface [&>*:first-child]:mt-0 [&>*:last-child]:mb-0",
        "[&_a]:text-info [&_a]:no-underline [&_a]:hover:underline",
        // Headings step up gently from the body text; the renderer's own
        // sizes (30/24/20px) tower over a 15px reply.
        "[&_h1]:text-heading-sm [&_h2]:text-lead [&_h3]:text-body-lg [&_h4]:text-body-md [&_h5]:text-body-md [&_h6]:text-body-md",
        // Raycast-style markdown tables: a rounded card with a quiet small-caps
        // header, hairline row separators and tabular figures.
        "[&_table]:w-full [&_table]:border-separate [&_table]:border-spacing-0 [&_table]:border-0 [&_table]:text-body-sm [&_table]:leading-inherit [&_table]:tabular-nums",
        "[&_tbody]:bg-transparent [&_thead]:bg-surface-muted",
        // Streamdown merges className again with its own tailwind-merge
        // (default config), which reads the size roles as colours and drops
        // them beside a colour in the same scope; the sizes therefore sit in
        // their own [&_table_*] scope. th and inline code keep the 20px
        // line-height their own text-sm gives them.
        "[&_table_td]:text-body-sm [&_table_td_code]:text-caption [&_table_td_code]:leading-5 [&_table_th]:text-caption-sm [&_table_th]:leading-5",
        "[&_th]:h-9 [&_th]:border-b [&_th]:border-border-base [&_th]:px-4 [&_th]:py-0 [&_th]:text-left [&_th]:font-medium [&_th]:tracking-eyebrow [&_th]:whitespace-nowrap [&_th]:uppercase",
        "[&_td]:border-b [&_td]:border-separator [&_td]:px-4 [&_td]:py-2 [&_td]:align-top [&_td]:text-foreground-body [&_td]:transition-colors",
        "[&_td_strong]:font-medium [&_td_strong]:text-foreground-base",
        "[&_td_code]:rounded [&_td_code]:bg-surface-hover [&_td_code]:px-1 [&_td_code]:py-px [&_td_code]:whitespace-nowrap [&_td_code]:text-foreground-body",
        "[&_tbody_tr:last-child_td]:border-b-0",
        "[&_tbody_tr:hover_td]:bg-surface-muted",
        // Also what re-renders Streamdown when the stream ends: its memo
        // compares the class, not the rehype plugins.
        isStreaming && STREAMING_CLASS,
        className,
      )}
      components={mergedComponents}
      plugins={STREAMDOWN_PLUGINS}
      remarkPlugins={REMARK_PLUGINS}
      rehypePlugins={rehypePluginsFor(from, isStreaming)}
      linkSafety={LINK_SAFETY}
      parseMarkdownIntoBlocksFn={parseEscapedBlocks}
      {...props}
    >
      {children}
    </Streamdown>
  );
}, areSameChildren);

function areSameChildren(
  prevProps: MessageResponseProps,
  nextProps: MessageResponseProps,
) {
  return (
    prevProps.children === nextProps.children &&
    prevProps.isStreaming === nextProps.isStreaming
  );
}

MessageResponse.displayName = "MessageResponse";

export type MessageToolbarProps = ComponentProps<"div">;

export const MessageToolbar = ({
  className,
  children,
  ...props
}: MessageToolbarProps) => (
  <div
    className={cn(
      "mt-4 flex w-full items-center justify-between gap-4",
      className,
    )}
    {...props}
  >
    {children}
  </div>
);
