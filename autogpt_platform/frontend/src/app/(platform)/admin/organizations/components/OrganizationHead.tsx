import type { OrgPlanSummary } from "@/app/api/__generated__/models/orgPlanSummary";
import { Text } from "@/components/atoms/Text/Text";
import { pluralize } from "../../users/helpers";
import { CustomerMark } from "./CustomerMark";

/** Whose organization a dialog is about. */
export function OrganizationHead({ org }: { org: OrgPlanSummary }) {
  return (
    <div className="flex items-center gap-3">
      <CustomerMark name={org.name} />
      <div className="flex min-w-0 flex-col">
        <Text variant="body" weight="medium" className="break-words">
          {org.name}
        </Text>
        <Text variant="small" tone="muted" className="break-words">
          {[
            org.owner_email ? `Owner: ${org.owner_email}` : null,
            // Never broken in two beside a long address.
            pluralize(org.members, "member").replace(" ", "\u00a0"),
          ]
            .filter(Boolean)
            .join(" · ")}
        </Text>
      </div>
    </div>
  );
}
