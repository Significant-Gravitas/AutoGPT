import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";
import type { HomeTaskFact } from "../../types";

interface Props {
  facts: HomeTaskFact[];
  /** `muted` sits on a card, under its ask; `raised` sits on a card's
   *  muted work pane, as a surface with a hairline. */
  variant?: "muted" | "raised";
}

const BOX = {
  muted: "mt-3.5 bg-surface-muted",
  raised: "border border-separator bg-surface",
};

/** Short facts as label and value rows: what a decision rests on (To,
 *  From, Sends), or what a starter will give. */
export function FactTable({ facts, variant = "muted" }: Props) {
  if (!facts.length) return null;
  return (
    <dl
      className={cn(
        "divide-y divide-separator rounded-2xl px-3.5 py-1",
        BOX[variant],
      )}
    >
      {facts.map((fact, index) => (
        <div
          key={`${index}:${fact.label}`}
          className="flex items-baseline justify-between gap-3 py-2.5"
        >
          <dt className="shrink-0">
            <Text as="span" variant="body-md" tone="secondary">
              {fact.label}
            </Text>
          </dt>
          <dd className="min-w-0 text-right break-words">
            <Text as="span" variant="body-md" tone="primary">
              {fact.value}
            </Text>
          </dd>
        </div>
      ))}
    </dl>
  );
}
