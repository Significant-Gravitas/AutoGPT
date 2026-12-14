import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { UserGroupIcon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { CreateExpertButton } from "@/components/organisms/CreateExpertDialog/CreateExpertButton";

export function EmptyTeamState() {
  return (
    <div className="flex flex-col items-center gap-3 rounded-xl border border-dashed border-border-strong bg-surface p-8 text-center">
      <span className="flex text-foreground-subtle">
        <Icon icon={UserGroupIcon} size={32} />
      </span>
      <Text variant="large" weight="medium" tone="primary">
        No hired experts yet
      </Text>
      <Text variant="body" tone="secondary" className="max-w-prose">
        Hire an expert from the marketplace and they will show up here, ready to
        work alongside Otto.
      </Text>
      <div className="flex flex-wrap items-center justify-center gap-2">
        <Button
          as="NextLink"
          href="/marketplace"
          variant="primary"
          size="small"
        >
          Browse the marketplace
        </Button>
        <CreateExpertButton />
      </div>
    </div>
  );
}
