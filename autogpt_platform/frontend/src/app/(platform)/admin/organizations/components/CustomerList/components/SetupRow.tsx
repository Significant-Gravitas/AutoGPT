import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { ArrowRight01Icon } from "@hugeicons/core-free-icons";
import { describeEnd, describePlan } from "../../CustomerSetups/helpers";
import {
  describeState,
  getSetupName,
  getStateWord,
  type SetupFix,
} from "../../CustomerSetups/states";
import { CustomerMark } from "../../CustomerMark";
import { StateWord } from "../../StateWord";
import { COLUMNS } from "./columns";
import { cn } from "@/lib/utils";

interface Props {
  setup: PendingCustomerSetup;
  isNew: boolean;
  onOpen: () => void;
  onFix: (fix: SetupFix) => void;
}

/** A customer who still waits for their plan. */
export function SetupRow({ setup, isNew, onOpen, onFix }: Props) {
  const { fix } = describeState(setup);
  const name = getSetupName(setup);
  const plan = describePlan(setup.tier, setup.seats);
  const lastDay = describeEnd(setup.ends_at);
  const state = (
    <StateWord kind={fix ? "needs" : "waiting"}>
      {getStateWord(setup)}
    </StateWord>
  );
  const fixLink = fix ? (
    <Button
      variant="link"
      size="inline"
      // Over the arrow's button, which covers the whole row.
      className="relative z-raised"
      onClick={() => onFix(fix.kind)}
    >
      {fix.label}
    </Button>
  ) : null;

  return (
    <li
      data-testid="customer-row"
      className={cn(
        "relative flex items-center gap-3 px-4 py-3 hover:bg-surface-muted md:grid md:gap-4",
        COLUMNS,
        isNew && "bg-surface-muted",
      )}
    >
      <div className="flex min-w-0 flex-1 items-center gap-3">
        <CustomerMark />
        <div className="flex min-w-0 flex-col items-start">
          <Text variant="body" weight="medium" className="max-w-full truncate">
            {name}
          </Text>
          <Text
            variant="small"
            tone="muted"
            className="hidden max-w-full truncate md:block"
          >
            {setup.email}
          </Text>
          <span className="flex max-w-full flex-col items-start gap-0.5 md:hidden">
            {state}
            {fixLink ?? (
              <Text
                variant="small"
                as="span"
                tone="muted"
                className="max-w-full truncate"
              >
                {`${plan} · ${lastDay}`}
              </Text>
            )}
          </span>
        </div>
      </div>
      <span className="hidden min-w-0 flex-col items-start md:flex">
        {state}
        {fixLink ? <span className="ml-3.5">{fixLink}</span> : null}
      </span>
      <Text variant="body" className="hidden truncate md:block">
        {plan}
      </Text>
      <Text variant="body" tone="secondary" className="hidden md:block">
        {lastDay}
      </Text>
      <span className="flex shrink-0 justify-end">
        <Button
          variant="ghost"
          size="icon-sm"
          tone="quiet"
          leadingIcon={ArrowRight01Icon}
          // Without a name, only the address tells one row from another.
          aria-label={
            setup.organization_name
              ? `Open ${name}`
              : `Open ${name}, ${setup.email}`
          }
          withTooltip={false}
          className="after:absolute after:inset-0"
          onClick={onOpen}
        />
      </span>
    </li>
  );
}
