"use client";

import { useState } from "react";
import { Text } from "@/components/atoms/Text/Text";
import { Collapsible } from "@/components/molecules/Collapsible/Collapsible";
import { ApprovalFields } from "@/components/organisms/ApprovalFields/ApprovalFields";
import { type ApprovalItem, hiddenFieldKeys } from "../../helpers";
import { codeBelow, codeName, showCodeLabel } from "../../plainWords";
import { CardLine } from "./CardReason";
import { PlainSummary } from "./PlainSummary";
import { useApprovalFields } from "./useApprovalFields";

interface Props {
  item: ApprovalItem;
}

export function CallDetails({ item }: Props) {
  const [isOpen, setIsOpen] = useState(false);
  const name = codeName(item.args);
  const { fields, lines } = item.folded;

  if (!item.plainWords)
    return (
      <>
        {item.plainWordsMissing && (
          <CardLine>
            No plain-words summary for this one. The {codeBelow(item)} is below.
          </CardLine>
        )}
        <CallFields item={item} />
      </>
    );

  return (
    <>
      <PlainSummary words={item.plainWords} below={codeBelow(item)} />
      <CallFields item={item} without={fields} />
      {fields.length > 0 && (
        <Collapsible
          open={isOpen}
          onOpenChange={setIsOpen}
          trigger={
            <Text variant="body" as="span" tone="secondary">
              {isOpen ? `Hide the ${name}` : showCodeLabel(item)}
            </Text>
          }
        >
          <div className="flex flex-col gap-2">
            {lines.map((line) => (
              <CardLine key={line}>{line}</CardLine>
            ))}
            <CallFields
              item={item}
              without={Object.keys(item.args).filter(
                (key) => !fields.includes(key),
              )}
            />
          </div>
        </Collapsible>
      )}
    </>
  );
}

interface CallFieldsProps {
  item: ApprovalItem;
  // Those that the card shows apart.
  without?: string[];
}

function CallFields({ item, without = [] }: CallFieldsProps) {
  const fields = useApprovalFields(item);
  return (
    <ApprovalFields
      fields={fields.labels}
      values={fields.values}
      clipped={item.clipped}
      hiddenKeys={[...hiddenFieldKeys(item), ...without]}
      idsWhenAlone={!item.headline.object}
      references={item.blockId ? [] : item.references}
      referenceTotals={item.referenceTotals}
    />
  );
}
