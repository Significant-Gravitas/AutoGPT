"use client";

import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";

const CHOICES = [
  {
    isPublic: false,
    label: "Confidential",
    description:
      "A server that can keep a secret. It gets a client secret, shown once.",
  },
  {
    isPublic: true,
    label: "Public",
    description:
      "An app on someone's computer or phone, which can't keep a secret. It signs in with PKCE and gets no secret.",
  },
] as const;

interface Props {
  value: boolean;
  onChange: (isPublic: boolean) => void;
}

export function ClientTypeChoice({ value, onChange }: Props) {
  return (
    <div className="flex flex-col gap-2">
      <Text id="client-type-label" as="span" variant="large" weight="medium">
        Client type
      </Text>
      <div
        role="radiogroup"
        aria-labelledby="client-type-label"
        className="grid gap-2 sm:grid-cols-2"
      >
        {CHOICES.map((choice) => {
          const checked = value === choice.isPublic;
          return (
            <label
              key={choice.label}
              className={cn(
                "flex cursor-pointer items-start gap-2 rounded-lg border p-3 transition-colors duration-fast hover:bg-surface-hover",
                checked ? "border-action" : "border-border-base",
              )}
            >
              <input
                type="radio"
                name="client-type"
                className="mt-1 shrink-0 accent-action"
                checked={checked}
                onChange={() => onChange(choice.isPublic)}
              />
              <span className="flex min-w-0 flex-col gap-0.5">
                <Text as="span" variant="body" weight="medium">
                  {choice.label}
                </Text>
                <Text as="span" variant="small" tone="secondary">
                  {choice.description}
                </Text>
              </span>
            </label>
          );
        })}
      </div>
    </div>
  );
}
