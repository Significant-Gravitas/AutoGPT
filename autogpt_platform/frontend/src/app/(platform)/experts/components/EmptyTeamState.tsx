import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { UserGroupIcon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { useExpertsLabels } from "@/services/experts/experts-label";
import { PlanLinkButton } from "./PlanLinkButton";

interface Props {
  companyName: string | null;
  /** Why nobody can be created. */
  offReason: string | null;
}

export function EmptyTeamState({ companyName, offReason }: Props) {
  const { createExpert } = useExpertsLabels();

  return (
    <div className="flex flex-col items-center justify-center gap-3 rounded-xl border border-dashed border-border-strong bg-surface p-8 text-center">
      <span className="flex text-foreground-subtle">
        <Icon icon={UserGroupIcon} size={32} />
      </span>
      <Text variant="large" weight="medium" tone="primary">
        {companyName
          ? `No hired experts at ${companyName} yet`
          : "No hired experts yet"}
      </Text>
      <Text variant="body" tone="secondary" className="max-w-prose">
        {companyName
          ? "Experts you hired somewhere else stay there. Hire one here and only you can use it."
          : "Hire an expert from the marketplace and they will show up here, ready to work alongside Otto."}
      </Text>
      <div className="flex flex-wrap items-center justify-center gap-2">
        {/* It only leads somewhere to look around, which needs no plan. */}
        <Button
          as="NextLink"
          href="/marketplace"
          variant="primary"
          size="small"
        >
          {companyName ? "Browse the Marketplace" : "Browse the marketplace"}
        </Button>
        <PlanLinkButton href="/raise" variant="secondary" offReason={offReason}>
          {createExpert}
        </PlanLinkButton>
      </div>
    </div>
  );
}
