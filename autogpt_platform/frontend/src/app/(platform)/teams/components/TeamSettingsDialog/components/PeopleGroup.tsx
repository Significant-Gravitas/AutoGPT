import type { IconSvgElement } from "@hugeicons/react";

import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";

import { type Face, FaceRow } from "../../FaceRow/FaceRow";

interface Props {
  icon: IconSvgElement;
  title: string;
  detail: string;
  // Undefined while they load, or when they can't be read.
  people: Face[] | undefined;
}

/** Whom a change to a team touches, and how. */
export function PeopleGroup({ icon, title, detail, people }: Props) {
  return (
    <li className="flex items-start gap-3 py-3">
      <span className="mt-0.5 flex size-8 shrink-0 items-center justify-center rounded-lg border border-border-base text-foreground-secondary">
        <Icon icon={icon} size={16} />
      </span>
      <div className="flex min-w-0 flex-1 flex-col gap-1.5">
        <div className="flex items-baseline gap-2">
          <Text variant="body" weight="medium">
            {title}
          </Text>
          {people ? (
            <Text variant="small" tone="muted" tabular>
              {people.length}
            </Text>
          ) : null}
        </div>
        <Text variant="small" tone="secondary">
          {detail}
        </Text>
        {people?.length ? <FaceRow people={people} /> : null}
      </div>
    </li>
  );
}
