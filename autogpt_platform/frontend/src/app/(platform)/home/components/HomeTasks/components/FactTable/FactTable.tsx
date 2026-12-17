import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";
import type { HomeTaskFact } from "../../types";

interface Props {
  facts: HomeTaskFact[];
  /** `muted` sits on a card, under its ask; `raised` sits on a card's
   *  muted work pane, as a surface with a hairline and tighter rows. */
  variant?: "muted" | "raised";
}

const LOOK = {
  muted: {
    box: "mt-3.5 bg-surface-muted",
    row: "py-2.5",
    text: "body-md",
    value: "normal",
  },
  raised: {
    box: "border border-separator bg-surface",
    row: "py-2",
    text: "body",
    value: "medium",
  },
} as const;

/** Short facts as label and value rows: what a decision rests on (To,
 *  From, Sends), or what a starter will give. */
export function FactTable({ facts, variant = "muted" }: Props) {
  if (!facts.length) return null;
  const look = LOOK[variant];
  return (
    <dl
      className={cn(
        "divide-y divide-separator rounded-2xl px-3.5 py-1",
        look.box,
      )}
    >
      {facts.map((fact, index) => (
        <div
          key={`${index}:${fact.label}`}
          className={cn("flex items-baseline justify-between gap-3", look.row)}
        >
          <dt className="shrink-0">
            <Text as="span" variant={look.text} tone="secondary">
              {fact.label}
            </Text>
          </dt>
          <dd className="min-w-0 text-right break-words">
            <Text
              as="span"
              variant={look.text}
              weight={look.value}
              tone="primary"
            >
              {fact.value}
            </Text>
          </dd>
        </div>
      ))}
    </dl>
  );
}
