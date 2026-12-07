import {
  Calendar03Icon,
  CheckmarkCircle02Icon,
  Loading03Icon,
} from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { ArtBar, ArtStage } from "./PanelArt";

/** A run in progress: one workflow running with its progress under it, the
 *  schedule that fires next, and a finished run fading off the bottom. */
export function ActivityArt() {
  return (
    <ArtStage>
      <div className="absolute inset-x-5 top-5 flex h-48 flex-col gap-1 rounded-xl bg-surface p-2 shadow-lg transition-transform duration-slow ease-out group-hover:-translate-y-1 motion-reduce:transition-none">
        <div className="flex flex-col gap-2 rounded-lg bg-surface-muted p-2.5">
          <div className="flex items-center gap-2">
            <Icon
              icon={Loading03Icon}
              size={14}
              tone="success"
              spin
              className="opacity-60"
            />
            <Text
              as="span"
              variant="caption-sm"
              weight="semibold"
              tone="primary"
              className="whitespace-nowrap"
            >
              Lead digest
            </Text>
            <span className="ml-auto flex rounded-pill bg-success-surface/70 px-2 py-0.5">
              <Text as="span" variant="tiny" weight="medium" tone="success">
                Running
              </Text>
            </span>
          </div>
          <span className="block h-1.5 overflow-hidden rounded-pill bg-surface-active">
            <span className="block h-full w-3/5 animate-pulse rounded-pill bg-success/45 motion-reduce:animate-none" />
          </span>
        </div>
        <div className="flex h-9 items-center gap-2 px-2.5">
          <Icon
            icon={Calendar03Icon}
            size={14}
            tone="info"
            className="opacity-60"
          />
          <Text
            as="span"
            variant="caption-sm"
            tone="secondary"
            className="whitespace-nowrap"
          >
            Weekly report
          </Text>
          <Text
            as="span"
            variant="caption-sm"
            tone="muted"
            tabular
            className="ml-auto whitespace-nowrap"
          >
            Mon 9:00
          </Text>
        </div>
        <div className="flex h-9 items-center gap-2 px-2.5">
          <Icon icon={CheckmarkCircle02Icon} size={14} tone="muted" />
          <ArtBar strong className="w-20" />
          <ArtBar className="ml-auto w-10" />
        </div>
      </div>
    </ArtStage>
  );
}
