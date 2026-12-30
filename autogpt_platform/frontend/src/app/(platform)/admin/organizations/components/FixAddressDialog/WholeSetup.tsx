import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import {
  describeEnd,
  describeCredits,
  describePlan,
} from "../CustomerSetups/helpers";
import { FactLine } from "../FactLine";

/** Everything a setup had. Once it is canceled, nothing else holds it. */
export function WholeSetup({ setup }: { setup: PendingCustomerSetup }) {
  const facts = [
    { label: "Organization", value: setup.organization_name ?? "No name yet" },
    { label: "Plan", value: describePlan(setup.tier, setup.seats) },
    { label: "Last day", value: describeEnd(setup.ends_at) },
    {
      label: "Credits",
      value: describeCredits(setup.credits, setup.credit_reference),
    },
    { label: "Note", value: setup.note ?? "None" },
    { label: "About", value: setup.about ?? "None" },
  ];

  return (
    <dl
      aria-label="What the setup had"
      className="flex flex-col divide-y divide-separator rounded-xl border border-border-base px-4"
    >
      {facts.map((fact) => (
        <FactLine key={fact.label} {...fact} keepsLines />
      ))}
    </dl>
  );
}
