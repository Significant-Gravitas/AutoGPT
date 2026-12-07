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
        {section.meta ? (
          <Text variant="small" tone="muted">
            {section.meta}
          </Text>
        ) : null}
        {section.markdown ? (
          // Streamdown's own class merge drops a size beside a colour, so
          // both sit on a wrapper the text takes them from.
          <Text as="div" variant="body-md" tone="body" className="break-words">
            <MessageResponse>{section.markdown}</MessageResponse>
          </Text>
        ) : null}
        {section.paragraphs.map((paragraph, index) => (
          <Text
            key={index}
            variant="body-md"
            tone="body"
            className="text-pretty break-words"
          >
            {paragraph}
          </Text>
        ))}
      </div>
    </div>
  );
}

export function PaneTitle({ children }: { children: string }) {
  return (
    <Text as="h3" variant="body-sm" weight="medium" tone="secondary">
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
