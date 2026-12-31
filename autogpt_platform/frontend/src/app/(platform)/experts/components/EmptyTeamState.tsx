import { Text } from "@/components/atoms/Text/Text";
import { UserGroupIcon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { useExpertsLabels } from "@/services/experts/experts-label";
import { PlanLinkButton } from "./PlanLinkButton";

interface Props {
  companyName: string | null;
  /** The company's plan has ended: nobody can be hired or created. */
  isReadOnly: boolean;
}

export function EmptyTeamState({ companyName, isReadOnly }: Props) {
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
        <PlanLinkButton
          href="/marketplace"
          variant="primary"
          isReadOnly={isReadOnly}
        >
          {companyName ? "Browse the Marketplace" : "Browse the marketplace"}
        </PlanLinkButton>
        <PlanLinkButton
          href="/raise"
          variant="secondary"
          isReadOnly={isReadOnly}
        >
          {createExpert}
        </PlanLinkButton>
      </div>
    </div>
  );
}
