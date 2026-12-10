import type { CollectionRuleInfo } from "@/app/api/__generated__/models/collectionRuleInfo";
import { Button } from "@/components/atoms/Button/Button";
import { Input } from "@/components/atoms/Input/Input";
import { Text } from "@/components/atoms/Text/Text";
import { useState } from "react";
import { centsFromDollars, limitLine } from "../../helpers";

interface Props {
  rule: CollectionRuleInfo;
  onSave(cents: number | null): void;
}

export function MonthlyLimit({ rule, onSave }: Props) {
  const [draft, setDraft] = useState<string | null>(null);
  const cap = rule.monthly_cap_cents ?? null;

  if (draft === null) {
    return (
      <div className="flex flex-wrap items-center gap-x-2">
        <Text variant="small" tone="muted">
          {limitLine(rule)}
        </Text>
        <Button
          variant="link-quiet"
          size="inline-xs"
          onClick={() => setDraft(cap === null ? "" : (cap / 100).toFixed(2))}
        >
          {cap === null ? "Set a limit" : "Change"}
        </Button>
      </div>
    );
  }

  const cents = centsFromDollars(draft);
  function save(value: number | null) {
    onSave(value);
    setDraft(null);
  }

  return (
    <form
      className="flex flex-wrap items-center gap-2"
      onSubmit={(event) => {
        event.preventDefault();
        if (cents !== null) save(cents);
      }}
    >
      <Input
        id={`monthly-limit-${rule.id}`}
        label={`Monthly limit for ${rule.name}`}
        hideLabel
        type="amount"
        amountPrefix="$"
        decimalCount={2}
        placeholder="$ a month"
        size="small"
        value={draft}
        onChange={(event) => setDraft(event.target.value)}
        wrapperClassName="!mb-0 w-32"
      />
      <Button type="submit" size="xs" disabled={cents === null}>
        Save
      </Button>
      {cap !== null ? (
        <Button
          type="button"
          variant="ghost"
          size="xs"
          onClick={() => save(null)}
        >
          Remove
        </Button>
      ) : null}
      <Button
        type="button"
        variant="ghost"
        size="xs"
        onClick={() => setDraft(null)}
      >
        Cancel
      </Button>
    </form>
  );
}
