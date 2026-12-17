"use client";

import { useState } from "react";
import { Button } from "@/components/atoms/Button/Button";
import { FieldValue } from "./components/FieldValue";
import { ReferenceValue } from "./components/ReferenceValue";
import {
  type FieldSpec,
  formattedText,
  humanize,
  isScheduleFormat,
  MAX_FIELDS,
  type Reference,
  visibleKeys,
} from "./helpers";

interface Props {
  // Labels and order from the tool's or block's input schema.
  fields: FieldSpec[];
  values: Record<string, unknown>;
  // Keys the server shortened; the approval still binds the whole value.
  clipped?: string[];
  // Keys the card's headline already names.
  hiddenKeys?: string[];
  idsWhenAlone?: boolean;
  // What the id arguments name; one shows as its name, linked when it has a page.
  references?: Reference[];
  // Ids per argument before clipping; a clipped list no longer counts itself.
  referenceTotals?: Record<string, number>;
  // The arguments the server says the card shows; null on older rows.
  shown?: string[] | null;
}

export function ApprovalFields({
  fields,
  values,
  clipped = [],
  hiddenKeys = [],
  idsWhenAlone = false,
  references = [],
  referenceTotals = {},
  shown = null,
}: Props) {
  const [showAll, setShowAll] = useState(false);
  const specs = new Map(fields.map((f) => [f.key, f]));
  const ordered = visibleKeys({
    keys: [...fields.map((f) => f.key), ...Object.keys(values)],
    values,
    hiddenKeys,
    idsWhenAlone,
    references,
    shown,
  })
    .map((key) => ({
      key,
      label: specs.get(key)?.label ?? humanize(key),
      format: specs.get(key)?.format,
    }))
    .filter(
      (field) =>
        !isScheduleFormat(field.format) ||
        formattedText(field.format, values[field.key]),
    );

  if (ordered.length === 0) return null;
  const visible = showAll ? ordered : ordered.slice(0, MAX_FIELDS);
  const more = ordered.length - visible.length;

  return (
    <div data-slot="approval-fields" className="flex flex-col gap-2">
      <dl
        data-slot="approval-fields-list"
        className="grid grid-cols-1 gap-x-4 gap-y-1.5 text-body sm:grid-cols-[minmax(5rem,9rem)_minmax(0,1fr)] sm:gap-y-2"
      >
        {visible.map((field) => (
          <div
            key={field.key}
            data-slot="approval-fields-row"
            className="contents"
          >
            <dt
              data-slot="approval-fields-label"
              className="text-foreground-tertiary sm:pt-px"
            >
              {field.label}
            </dt>
            <dd
              data-slot="approval-fields-value"
              className="mb-1.5 min-w-0 [overflow-wrap:anywhere] text-foreground-strong sm:mb-0"
            >
              <FieldOrReference
                name={field.key}
                value={values[field.key]}
                format={field.format}
                clipped={clipped.includes(field.key)}
                references={references}
                total={referenceTotals[field.key]}
              />
            </dd>
          </div>
        ))}
      </dl>
      {more > 0 && (
        <Button
          variant="link"
          size="inline"
          className="self-start"
          onClick={() => setShowAll(true)}
        >
          Show {more} more
        </Button>
      )}
    </div>
  );
}

interface FieldOrReferenceProps {
  name: string;
  value: unknown;
  format?: string | null;
  clipped: boolean;
  references: Reference[];
  total?: number;
}

function FieldOrReference({
  name,
  value,
  format,
  clipped,
  references,
  total,
}: FieldOrReferenceProps) {
  const refs = references.filter((ref) => ref.key === name);
  // An id that resolved to no name is counted in "+N more", never shown.
  const named = refs.filter((ref) => ref.name);
  if (!named.length)
    return (
      <FieldValue name={name} value={value} format={format} clipped={clipped} />
    );
  const counted = Array.isArray(value)
    ? value.filter((v) => typeof v === "string" && v.trim()).length
    : refs.length;
  return <ReferenceValue refs={named} total={total ?? counted} />;
}
