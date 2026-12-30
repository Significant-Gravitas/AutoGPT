import { PlusSignIcon } from "@hugeicons/core-free-icons";

import { Button } from "@/components/Button";
import { PanelEmptyState } from "@/components/PanelEmptyState";

import { ProviderTile } from "./ProviderTile";

interface Props {
  /** Who would use the services: Otto or an expert. */
  name: string;
  onAdd: () => void;
}

export function ConnectionsEmptyState({ name, onAdd }: Props) {
  return (
    <PanelEmptyState
      tiles={[
        <ProviderTile key="slack" name="Slack" logoID="slack" size={36} />,
        <ProviderTile key="notion" name="Notion" logoID="notion" size={36} />,
        <ProviderTile key="google" name="Google" logoID="google" size={36} />,
      ]}
      title="No connections yet"
      description={`Connect a service and ${name} can use it for you.`}
    >
      <Button label="Add connection" onPress={onAdd} size="small" leadingIcon={PlusSignIcon} />
    </PanelEmptyState>
  );
}
