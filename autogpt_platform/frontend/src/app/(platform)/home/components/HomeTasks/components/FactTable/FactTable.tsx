import { Text } from "@/components/atoms/Text/Text";
import type { HomeTaskFact } from "../../types";

interface Props {
  facts: HomeTaskFact[];
  /** The id of the fact that names the task, for the buttons it describes. */
  namesId?: string;
}

/** The few facts the decision rests on: To, From, Sends. */
export function FactTable({ facts, namesId }: Props) {
  if (!facts.length) return null;
  return (
    <dl className="mt-3.5 divide-y divide-separator rounded-2xl bg-surface-muted px-3.5 py-1">
      {facts.map((fact) => (
        <div
          key={fact.label}
          className="flex items-baseline justify-between gap-3 py-2.5"
        >
          <dt className="shrink-0">
            <Text as="span" variant="body-md" tone="secondary">
              {fact.label}
            </Text>
          </dt>
          <dd
            id={fact.names ? namesId : undefined}
            className="min-w-0 text-right break-words"
          >
            <Text as="span" variant="body-md" tone="primary">
              {fact.value}
            </Text>
          </dd>
        </div>
      ))}
    </dl>
  );
}
