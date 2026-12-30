import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";
import { ArrowRight01Icon } from "@hugeicons/core-free-icons";
import { CustomerMark } from "../../CustomerMark";
import { describeEnd } from "../../CustomerSetups/helpers";
import { StateWord } from "../../StateWord";
import {
  canRenew,
  type Customer,
  describeCustomer,
  describeSeats,
} from "../customers";
import { COLUMNS } from "./columns";

interface Props {
  customer: Customer;
  onOpen: () => void;
  onRenew: () => void;
}

/** A customer who has their organization. */
export function OrganizationRow({ customer, onOpen, onRenew }: Props) {
  const { name, ownerEmail, member } = customer;
  const plan = describeSeats(customer);
  const lastDay = customer.tier ? describeEnd(customer.endsAt) : null;
  const isActive = customer.state === "active" || customer.state === "ending";
  const state = (
    <StateWord kind={isActive ? "active" : "ended"}>
      {describeCustomer(customer)}
    </StateWord>
  );

  return (
    <li
      data-testid="customer-row"
      className={cn(
        "relative flex items-center gap-3 px-4 py-3 hover:bg-surface-muted md:grid md:gap-4",
        COLUMNS,
      )}
    >
      <button
        type="button"
        aria-label={`Open ${name}`}
        onClick={onOpen}
        className="absolute inset-0 outline-none focus-visible:ring-2 focus-visible:ring-focus focus-visible:ring-inset"
      />
      <div className="flex min-w-0 flex-1 items-center gap-3">
        <CustomerMark name={name} />
        <div className="flex min-w-0 flex-col items-start">
          <Text variant="body" weight="medium" className="max-w-full truncate">
            {name}
          </Text>
          {ownerEmail ? (
            <Text
              variant="small"
              tone="muted"
              className="hidden max-w-full truncate md:block"
            >
              {ownerEmail}
            </Text>
          ) : null}
          {member ? (
            <Text variant="small" tone="muted" className="max-w-full break-all">
              {`${member} is a member`}
            </Text>
          ) : null}
          <span className="flex max-w-full flex-col items-start gap-0.5 md:hidden">
            {state}
            {lastDay ? <PlanLine plan={plan} lastDay={lastDay} /> : null}
          </span>
        </div>
      </div>
      <span className="hidden min-w-0 flex-col items-start md:flex">
        {state}
      </span>
      <Text variant="body" className="hidden truncate md:block">
        {plan}
      </Text>
      <Text variant="body" tone="secondary" className="hidden md:block">
        {lastDay}
      </Text>
      <span className="flex shrink-0 items-center justify-end">
        {canRenew(customer) ? (
          <Button
            variant="secondary"
            size="small"
            aria-label={`Renew ${name}`}
            className="relative z-raised"
            onClick={onRenew}
          >
            Renew
          </Button>
        ) : (
          <Icon
            icon={ArrowRight01Icon}
            size={16}
            tone="muted"
            aria-hidden
            className="mr-2"
          />
        )}
      </span>
    </li>
  );
}

interface PlanLineProps {
  plan: string | null;
  lastDay: string;
}

/** Beside "Renew" there may be no room for both on one line. The day then
 * stands alone on the second: the dot between them is drawn left of the day,
 * where the line's own edge cuts it off. */
function PlanLine({ plan, lastDay }: PlanLineProps) {
  return (
    <span className="max-w-full overflow-hidden">
      <span className="-ml-3 flex flex-wrap">
        {[plan, lastDay].map((part, index) => (
          <span key={index} className="relative pl-3 whitespace-nowrap">
            <Text
              variant="small"
              as="span"
              tone="muted"
              className="absolute left-1"
              aria-hidden
            >
              ·
            </Text>
            <Text variant="small" as="span" tone="muted">
              {part}
            </Text>
          </span>
        ))}
      </span>
    </span>
  );
}
