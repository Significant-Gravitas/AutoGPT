import { Text } from "@/components/atoms/Text/Text";
import { MessageResponse } from "@/components/organisms/Message/Message";
import type { HomeTaskPreviewSection } from "../../types";

interface Props {
  section: HomeTaskPreviewSection;
}

/** One piece of the work, shown as itself: an email, a draft, a reply. */
export function PreviewPaper({ section }: Props) {
  return (
    <div className="flex flex-col gap-2">
      {section.title ? <PaneTitle>{section.title}</PaneTitle> : null}
      <div className="flex flex-col gap-2 rounded-xl bg-surface px-4 py-3.5 smooth-shadow-ring-sm">
        <PreviewBody section={section} />
      </div>
    </div>
  );
}

interface BodyProps extends Props {
  /** `row`: inside a part's row, a step smaller than the row's title is. */
  size?: "paper" | "row";
}

/** A piece's meta line and its text, without the paper: inside a part's
 *  row once it opens. */
export function PreviewBody({ section, size = "paper" }: BodyProps) {
  const variant = size === "row" ? "body" : "body-md";
  return (
    <>
      {section.meta ? (
        <Text variant="small" tone="muted">
          {section.meta}
        </Text>
      ) : null}
      {section.markdown ? (
        // Streamdown's own class merge drops a size beside a colour, so
        // both sit on a wrapper the text takes them from.
        <Text as="div" variant={variant} tone="body" className="break-words">
          <MessageResponse>{section.markdown}</MessageResponse>
        </Text>
      ) : null}
      {section.paragraphs.map((paragraph, index) => (
        <Text
          key={index}
          variant={variant}
          tone="body"
          className="text-pretty break-words"
        >
          {paragraph}
        </Text>
      ))}
    </>
  );
}

/** A pane's title: h5 under a card's h4 question on Home; h4 under the
 *  first visit's starter, whose question is h3. */
export function PaneTitle({
  children,
  as = "h5",
}: {
  children: string;
  as?: "h4" | "h5";
}) {
  return (
    <Text as={as} variant="body-sm" weight="medium" tone="secondary">
      {children}
    </Text>
  );
}

export function PaneNote({ children }: { children?: string }) {
  if (!children) return null;
  return (
    <Text variant="body-sm" tone="secondary" className="mt-3.5 text-pretty">
      {children}
    </Text>
  );
}
