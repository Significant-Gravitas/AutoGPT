import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { CreateOrgDialog } from "@/components/contextual/CreateOrgDialog/CreateOrgDialog";
import { Logout03Icon } from "@hugeicons/core-free-icons";
import { useState } from "react";

interface Props {
  organizationName: string | null;
  about: string | null;
}

// The buyer's first page when their team plan waits for an organization. Once
// they create it, onboarding starts over there, covered by the plan.
export function TeamPlanStart({ organizationName, about }: Props) {
  const [isCreating, setIsCreating] = useState(false);

  return (
    <div className="flex min-h-screen w-full flex-col items-center justify-center gap-6 px-4 py-16 text-center">
      <div className="flex max-w-md flex-col gap-2">
        <Text variant="h3" as="h1">
          Your team plan is ready
        </Text>
        <Text variant="lead" tone="secondary">
          {organizationName
            ? `Create ${organizationName} to start.`
            : "Name your organization to start."}{" "}
          Its plan and seats are already set up, so you can invite your team
          right away.
        </Text>
      </div>
      <Button size="large" onClick={() => setIsCreating(true)}>
        Create your organization
      </Button>
      <CreateOrgDialog
        open={isCreating}
        onOpenChange={setIsCreating}
        forTeamPlan
        requiredName={organizationName}
        about={about}
      />
      <Button
        as="NextLink"
        href="/logout"
        variant="toggle"
        size="xs"
        shape="sharp"
        leadingIcon={Logout03Icon}
        className="absolute bottom-6 left-6"
      >
        Log out
      </Button>
    </div>
  );
}
