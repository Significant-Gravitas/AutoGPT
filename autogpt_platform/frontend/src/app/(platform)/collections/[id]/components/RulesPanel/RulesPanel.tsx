import type { CollectionRuleInfo } from "@/app/api/__generated__/models/collectionRuleInfo";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Switch } from "@/components/atoms/Switch/Switch";
import { Text } from "@/components/atoms/Text/Text";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";
import { Delete02Icon } from "@hugeicons/core-free-icons";
import { costLine, ruleSentence, runsLine } from "./helpers";
import { MonthlyLimit } from "./components/MonthlyLimit/MonthlyLimit";
import { useRulesPanel } from "./useRulesPanel";

interface Props {
  collectionID: string;
  zone: string | null;
  dateFields: string[];
}

export function RulesPanel({ collectionID, zone, dateFields }: Props) {
  const panel = useRulesPanel(collectionID);
  return (
    <section id="rules" aria-label="Rules" className="flex flex-col gap-2">
      <Text variant="body" weight="medium" as="h2">
        Rules
      </Text>
      <Text variant="small" tone="secondary">
        A rule runs one of your workflows as you: when a row changes, within 15
        seconds, or on a date in a row, at 07:00 your time. Ask Otto to set one:
        &ldquo;When a deal moves to Closed won, run Send welcome pack.&rdquo; or
        &ldquo;Three days before an invoice is due, run Send reminder.&rdquo;
      </Text>
      {panel.error ? (
        <ErrorCard
          context="your rules"
          httpError={{
            message:
              panel.error instanceof Error ? panel.error.message : undefined,
          }}
          onRetry={panel.retry}
        />
      ) : null}
      {!panel.isLoading && !panel.error && panel.rules.length === 0 ? (
        <Text variant="small" tone="secondary">
          No rules yet.
        </Text>
      ) : null}
      <ul className="flex flex-col gap-2">
        {panel.rules.map((rule) => (
          <RuleItem
            key={rule.id}
            rule={rule}
            zone={rule.field && dateFields.includes(rule.field) ? zone : null}
            onEnabled={(enabled) => panel.setEnabled(rule.id, enabled)}
            onLimit={(cents) => panel.setLimit(rule.id, cents)}
            onDelete={() => panel.deleteRule(rule.id)}
          />
        ))}
      </ul>
    </section>
  );
}

function RuleItem({
  rule,
  zone,
  onEnabled,
  onLimit,
  onDelete,
}: {
  rule: CollectionRuleInfo;
  zone: string | null;
  onEnabled(enabled: boolean): void;
  onLimit(cents: number | null): void;
  onDelete(): void;
}) {
  const isOn = rule.enabled && !rule.paused_reason;
  return (
    <li className="flex items-start gap-3 rounded-xl border border-border-base bg-surface p-3">
      <Switch
        aria-label={`Rule ${rule.name}`}
        checked={isOn}
        onCheckedChange={onEnabled}
        className="mt-0.5"
      />
      <div className="flex min-w-0 flex-1 flex-col gap-0.5">
        <Text variant="body-sm" weight="medium">
          {rule.name}
        </Text>
        <Text variant="small" tone="secondary">
          {ruleSentence(rule, zone)}
        </Text>
        {rule.enabled && rule.paused_reason ? (
          <Text variant="small" tone="warning-strong">
            Paused: {rule.paused_reason}. Switch it on to resume; the changes it
            skipped won&rsquo;t run.
          </Text>
        ) : (
          <Text variant="small" tone="muted">
            {runsLine(rule)}
          </Text>
        )}
        <Text variant="small" tone="muted">
          {costLine(rule)}
        </Text>
        <MonthlyLimit rule={rule} onSave={onLimit} />
      </div>
      <Button
        variant="ghost"
        size="icon-2xs"
        tone="quiet-danger"
        aria-label={`Delete rule ${rule.name}`}
        onClick={onDelete}
      >
        <Icon icon={Delete02Icon} size={14} />
      </Button>
    </li>
  );
}
