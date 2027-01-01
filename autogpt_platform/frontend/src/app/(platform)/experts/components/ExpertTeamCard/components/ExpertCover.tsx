import { expertPastel } from "@/components/molecules/ExpertAvatar/colors";
import { coverClassFor } from "@/app/(platform)/raise/components/ColorStep/helpers";
import { Icon } from "@/components/atoms/Icon/Icon";
import { cn } from "@/lib/utils";
import {
  Activity01Icon,
  Alert01Icon,
  PauseIcon,
} from "@hugeicons/core-free-icons";
import type { IconSvgElement } from "@hugeicons/react";
import Image from "next/image";
import type { ExpertRosterStatus } from "../../../helpers";

export type CoverStatus = ExpertRosterStatus | "built-in" | "paused";

/** Only the states that ask something of the user get a badge; "idle" and
 *  "built-in" are the resting state and say nothing the card does not. */
const STATUS_STYLES: Partial<
  Record<
    CoverStatus,
    { label: string; className: string; icon: IconSvgElement }
  >
> = {
  working: {
    label: "Working",
    className: "bg-success-surface text-success-foreground",
    icon: Activity01Icon,
  },
  "needs-you": {
    label: "Needs you",
    className: "bg-warning-surface text-warning-foreground",
    icon: Alert01Icon,
  },
  paused: {
    label: "Paused",
    className: "bg-warning-surface text-warning-foreground",
    icon: PauseIcon,
  },
};

interface Props {
  className?: string;
  color: string | undefined;
  status?: CoverStatus;
  /** Cover picture washed over the colour, so the pastel shows through. */
  art?: string | null;
}

export function ExpertCover({ className, color, status, art }: Props) {
  const statusStyle = status ? (STATUS_STYLES[status] ?? null) : null;

  return (
    <div
      style={
        color?.startsWith("#")
          ? // oxlint-disable-next-line design-system/no-inline-styles -- the cover colour is per-expert data (a pastel of the expert's hex)
            { backgroundColor: expertPastel(color) }
          : undefined
      }
      className={cn(
        "relative h-24 w-full overflow-hidden rounded-lg bg-surface-hover",
        coverClassFor(color ?? null),
        className,
      )}
    >
      {art ? (
        <Image
          src={art}
          alt=""
          fill
          sizes="(min-width: 1024px) 33vw, (min-width: 768px) 50vw, 100vw"
          className="object-contain opacity-30"
        />
      ) : null}
      {statusStyle ? (
        <span
          className={cn(
            "absolute right-3 bottom-3 flex items-center gap-1 rounded-md px-2 py-0.5 font-sans text-caption font-medium",
            statusStyle.className,
          )}
        >
          <Icon icon={statusStyle.icon} size={13} />
          {statusStyle.label}
        </span>
      ) : null}
    </div>
  );
}
