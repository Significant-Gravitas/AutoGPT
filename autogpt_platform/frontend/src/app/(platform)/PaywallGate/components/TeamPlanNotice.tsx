import { useGetV2GetPersonalOrganizationContext } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { CreateOrgDialog } from "@/components/contextual/CreateOrgDialog/CreateOrgDialog";
import { useState } from "react";

export function TeamPlanNotice() {
  const [isCreating, setIsCreating] = useState(false);
  const { data: plan } = useGetV2GetPersonalOrganizationContext({
    query: {
      select: (res) =>
        res.status === 200 && res.data.team_plan_waiting
          ? { organizationName: res.data.team_plan_organization_name }
          : null,
    },
  });
  if (!plan) return null;
  return (
    <div className="flex w-full flex-col items-center gap-3 rounded-xl border border-border-base bg-surface-muted px-4 py-3 text-center md:flex-row md:justify-between md:text-left">
      <Text variant="body" tone="body">
        Your team plan is ready. Create your organization to start using it.
      </Text>
      <Button
        variant="primary"
        size="small"
        className="shrink-0"
        onClick={() => setIsCreating(true)}
      >
        Create organization
      </Button>
      <CreateOrgDialog
        open={isCreating}
        onOpenChange={setIsCreating}
        requiredName={plan.organizationName}
      />
    </div>
  );
}
