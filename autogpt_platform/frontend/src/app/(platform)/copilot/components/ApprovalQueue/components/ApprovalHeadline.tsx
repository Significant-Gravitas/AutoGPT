import { ReferenceLink } from "@/components/organisms/ApprovalFields/components/ReferenceLink";
import { Text } from "@/components/atoms/Text/Text";
import { COPILOT_TOOL_CATALOG } from "../../ToolChain/toolCatalog";
import { RowIcon } from "../../ToolChain/RowIcon";
import type { ApprovalItem } from "../helpers";

interface Props {
  item: ApprovalItem;
  // Inside a button a heading is not allowed, so the line renders a span.
  compact?: boolean;
  // Inside a task card, whose title is an h3, the headline is an h4.
  headingLevel?: "h3" | "h4";
}

export function ApprovalHeadline({
  item,
  compact = false,
  headingLevel = "h3",
}: Props) {
  const category = COPILOT_TOOL_CATALOG[item.toolName]?.category ?? "other";
  return (
    <div className="flex min-w-0 items-start gap-2.5">
      <span
        aria-hidden="true"
        className="flex size-7 shrink-0 items-center justify-center rounded-lg border border-border-base bg-surface"
      >
        <RowIcon
          row={{ key: item.reviewId, category, text: "", state: "done" }}
        />
      </span>
      <div className="min-w-0 flex-1 pt-0.5">
        <Text
          variant="body"
          as={compact ? "span" : headingLevel}
          tone="primary"
          className={compact ? "block truncate" : "text-pretty"}
        >
          <HeadlineText item={item} linked={!compact} />
        </Text>
      </div>
      {item.subject.irreversible && (
        <span className="mt-0.5 shrink-0 rounded-md bg-error-surface px-1.5 py-0.5 text-caption font-medium text-error-foreground">
          Can&apos;t be undone
        </span>
      )}
    </div>
  );
}

interface HeadlineTextProps {
  item: ApprovalItem;
  // Off wherever the line is itself a button.
  linked?: boolean;
}

export function HeadlineText({ item, linked = false }: HeadlineTextProps) {
  const { ask, object } = item.headline;
  const reference = linked ? objectReference(item) : null;
  return (
    <>
      {ask}
      {object && (
        <>
          {" "}
          <b className="font-semibold" translate="no">
            {reference ? (
              <ReferenceLink reference={reference}>{object}</ReferenceLink>
            ) : (
              object
            )}
          </b>
        </>
      )}
    </>
  );
}

// The headline names a resolved id's thing, and its field is hidden, so its link and card live here.
function objectReference(item: ApprovalItem) {
  const [key] = item.headlineKeys;
  return item.references.find((ref) => ref.key === key && ref.name) ?? null;
}
