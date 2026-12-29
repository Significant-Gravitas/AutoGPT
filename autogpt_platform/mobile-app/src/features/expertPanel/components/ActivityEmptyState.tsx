import { Clock01Icon, ComputerIcon, Tick02Icon } from "@hugeicons/core-free-icons";

import { Button } from "@/components/Button";
import { Icon } from "@/components/Icon";
import { PanelEmptyState } from "@/components/PanelEmptyState";
import { useColors } from "@/lib/theme";

interface Props {
  description: string;
  /** Shows "Add routine" when set. */
  onAdd?: () => void;
}

// One tile per thing the tab lists: upcoming routines, finished runs, and
// the expert's computer.
export function ActivityEmptyState({ description, onAdd }: Props) {
  const colors = useColors();
  return (
    <PanelEmptyState
      tiles={[
        <Icon key="upcoming" icon={Clock01Icon} size={22} color={colors.sky} />,
        <Icon key="computer" icon={ComputerIcon} size={22} color={colors.success} />,
        <Icon key="recent" icon={Tick02Icon} size={22} color={colors.brand} />,
      ]}
      title="Nothing to show yet"
      description={description}
    >
      {onAdd ? (
        <Button label="Add routine" onPress={onAdd} variant="secondary" size="small" />
      ) : null}
    </PanelEmptyState>
  );
}
