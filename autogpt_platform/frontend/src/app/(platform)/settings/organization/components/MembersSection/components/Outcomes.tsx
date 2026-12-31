import type { IconSvgElement } from "@hugeicons/react";

import { Badge } from "@/components/atoms/Badge/Badge";

import { IconRow } from "./IconRow";

const BADGES = { deleted: "error", kept: "success", moved: "info" } as const;

export interface Outcome {
  icon: IconSvgElement;
  title: string;
  detail?: string;
  fate: keyof typeof BADGES;
  badge: string;
}

interface Props {
  outcomes: Outcome[];
}

// What happens to each thing: a line and its answer.
export function Outcomes({ outcomes }: Props) {
  return (
    <ul className="flex flex-col divide-y divide-separator">
      {outcomes.map(({ icon, title, detail, fate, badge }) => (
        <IconRow key={title} icon={icon} title={title} detail={detail}>
          {/* It can hold an organization's name, which can be long. */}
          <Badge variant={BADGES[fate]} size="small" className="max-w-36">
            <span className="truncate">{badge}</span>
          </Badge>
        </IconRow>
      ))}
    </ul>
  );
}
