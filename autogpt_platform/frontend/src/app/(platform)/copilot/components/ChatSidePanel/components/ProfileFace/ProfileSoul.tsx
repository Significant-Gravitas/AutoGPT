"use client";

import { Text } from "@/components/atoms/Text/Text";
import { StackSection } from "../../../WorkspaceFileCards/components/StackSection";

export interface Soul {
  identity: string | null;
  voice: string | null;
  boundaries: string | null;
}

const ENTRIES: { key: keyof Soul; label: string }[] = [
  { key: "identity", label: "Identity" },
  { key: "voice", label: "Voice" },
  { key: "boundaries", label: "Boundaries" },
];

/** The expert's Soul, read-only: who it is, how it speaks and what it won't
 *  do. It is edited on the expert's own page. */
export function ProfileSoul(soul: Soul) {
  return (
    <StackSection title="Soul">
      <dl className="flex flex-col gap-3 px-2.5 py-2">
        {ENTRIES.map(({ key, label }) => (
          <div key={key} className="flex flex-col gap-0.5">
            <Text as="dt" variant="body" tone="muted">
              {label}
            </Text>
            <Text
              as="dd"
              variant="body"
              tone="primary"
              className="line-clamp-6 whitespace-pre-line"
            >
              {soul[key] || "Not set yet."}
            </Text>
          </div>
        ))}
      </dl>
    </StackSection>
  );
}
