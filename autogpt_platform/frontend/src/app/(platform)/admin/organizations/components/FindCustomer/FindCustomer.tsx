"use client";

import type { OrgPlanSummary } from "@/app/api/__generated__/models/orgPlanSummary";
import { Button } from "@/components/atoms/Button/Button";
import { Input } from "@/components/atoms/Input/Input";
import { Text } from "@/components/atoms/Text/Text";
import { ArrowRight01Icon } from "@hugeicons/core-free-icons";
import type { FormEvent } from "react";
import { AdminSection } from "../../../components/AdminSection";
import { pluralize } from "../../../users/helpers";
import { CustomerMark } from "../CustomerMark";
import { useFindCustomer } from "./useFindCustomer";

interface Props {
  onOpen: (org: OrgPlanSummary) => void;
  /** The only one there is, without a press. */
  onFound: (org: OrgPlanSummary) => void;
}

export function FindCustomer({ onOpen, onFound }: Props) {
  const find = useFindCustomer(onFound);

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    find.lookUp();
  }

  return (
    <AdminSection
      title="Find a customer"
      description="A customer who has their plan isn't in the list yet. Look one up by its owner's or a member's email."
    >
      <div className="ph-no-capture flex flex-col gap-3">
        <form
          onSubmit={handleSubmit}
          className="flex flex-col gap-3 md:flex-row md:items-end"
        >
          <Input
            id="find-customer-email"
            label="Owner or member email"
            labelVariant="body"
            type="email"
            size="small"
            textSize="body-lg"
            autoComplete="off"
            spellCheck={false}
            placeholder="name@company.com"
            value={find.email}
            onChange={(event) => find.setEmail(event.target.value)}
            wrapperClassName="!mb-0 md:flex-1"
          />
          <Button
            type="submit"
            variant="secondary"
            size="small"
            loading={find.isLookingUp}
            disabled={!find.email.trim()}
            // The field keeps 2px under itself.
            className="shrink-0 md:mb-0.5"
          >
            Look up
          </Button>
        </form>
        <div aria-live="polite">
          <Found find={find} onOpen={onOpen} />
        </div>
      </div>
    </AdminSection>
  );
}

interface FoundProps extends Pick<Props, "onOpen"> {
  find: ReturnType<typeof useFindCustomer>;
}

function Found({ find, onOpen }: FoundProps) {
  const { found } = find;
  if (!found) return null;
  if (found.kind === "failed") {
    return (
      <div className="flex items-center justify-between gap-3">
        <Text variant="body" tone="secondary" className="break-words">
          {`Couldn't load the team organizations of ${found.email}.`}
        </Text>
        <Button
          variant="secondary"
          size="small"
          onClick={find.retry}
          className="shrink-0"
        >
          Retry
        </Button>
      </div>
    );
  }
  if (found.kind === "nobody") {
    return (
      <Text variant="body" tone="secondary" className="break-words">
        {`No account signs in with ${found.email}.`}
      </Text>
    );
  }
  const { organizations } = found;
  if (organizations.length === 0) {
    return (
      <Text variant="body" tone="secondary" className="break-words">
        {`${found.email} isn't in any team organization.`}
      </Text>
    );
  }
  return (
    <div className="flex flex-col gap-1">
      <Text variant="body" tone="secondary" className="break-words">
        {`${found.email} is in ${pluralize(organizations.length, "team organization")}.`}
      </Text>
      <ul className="divide-y divide-separator">
        {organizations.map((org) => (
          <li
            key={org.org_id}
            className="relative flex items-center gap-3 py-3 hover:bg-surface-muted"
          >
            <CustomerMark name={org.name} />
            <div className="flex min-w-0 flex-1 flex-col">
              <Text variant="body" weight="medium" className="truncate">
                {org.name}
              </Text>
              {org.owner_email ? (
                <Text variant="small" tone="muted" className="truncate">
                  {`Owner: ${org.owner_email}`}
                </Text>
              ) : null}
            </div>
            <Button
              variant="ghost"
              size="icon-sm"
              tone="quiet"
              leadingIcon={ArrowRight01Icon}
              aria-label={`Open ${org.name}`}
              withTooltip={false}
              className="after:absolute after:inset-0"
              onClick={() => onOpen(org)}
            />
          </li>
        ))}
      </ul>
    </div>
  );
}
