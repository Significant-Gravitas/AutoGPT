import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { useCoveringOrgNotice } from "./useCoveringOrgNotice";

export function CoveringOrgNotice() {
  const { coveringOrg, openCoveringOrg } = useCoveringOrgNotice();
  if (!coveringOrg) return null;
  return (
    <div className="flex w-full flex-col items-center gap-3 rounded-xl border border-border-base bg-surface-muted px-4 py-3 text-center md:flex-row md:justify-between md:text-left">
      <Text variant="body" tone="body">
        {`${coveringOrg.name}'s plan covers your work there. Your personal organization needs a plan of its own.`}
      </Text>
      <Button
        variant="secondary"
        size="small"
        className="shrink-0"
        onClick={openCoveringOrg}
      >
        {`Open ${coveringOrg.name}`}
      </Button>
    </div>
  );
}
