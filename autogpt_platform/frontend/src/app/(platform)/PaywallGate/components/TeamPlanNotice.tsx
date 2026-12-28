import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { CreateOrgDialog } from "@/components/contextual/CreateOrgDialog/CreateOrgDialog";
import { useState } from "react";

interface Props {
  organizationName: string | null;
  about: string | null;
}

export function TeamPlanNotice({ organizationName, about }: Props) {
  const [isCreating, setIsCreating] = useState(false);

  return (
    <div className="flex w-full flex-col items-center gap-4 py-6 text-center">
      <Text variant="body" tone="body">
        Create your organization to start using it.
      </Text>
      <Button variant="primary" onClick={() => setIsCreating(true)}>
        Create organization
      </Button>
      <CreateOrgDialog
        open={isCreating}
        onOpenChange={setIsCreating}
        forTeamPlan
        requiredName={organizationName}
        about={about}
      />
    </div>
  );
}
