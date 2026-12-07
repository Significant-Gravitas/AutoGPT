import { CheckmarkCircle02Icon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { IntegrationLogo } from "@/components/molecules/IntegrationLogo/IntegrationLogo";
import { cn } from "@/lib/utils";
import { ArtStage } from "./PanelArt";

const TILE_CLASS =
  "absolute top-8 flex size-16 items-center justify-center rounded-2xl bg-surface transition-transform duration-slow ease-out motion-reduce:transition-none";

/** Three services side by side, the middle one forward and marked as
 *  connected. */
export function ToolsArt() {
  return (
    <ArtStage>
      <div
        className={cn(
          TILE_CLASS,
          "left-8 -rotate-6 shadow-sm group-hover:-translate-x-1.5",
        )}
      >
        <IntegrationLogo provider="notion" size={26} />
      </div>
      <div
        className={cn(
          TILE_CLASS,
          "right-8 rotate-6 shadow-sm group-hover:translate-x-1.5",
        )}
      >
        <IntegrationLogo provider="google" size={26} />
      </div>
      <div
        className={cn(
          TILE_CLASS,
          "top-6 left-1/2 size-20 -translate-x-1/2 shadow-lg group-hover:-translate-y-1",
        )}
      >
        <IntegrationLogo provider="slack" size={32} />
      </div>
      <div className="absolute bottom-5 left-1/2 flex -translate-x-1/2 items-center gap-1.5 rounded-pill bg-surface px-2.5 py-1 shadow-sm">
        <Icon icon={CheckmarkCircle02Icon} size={14} tone="success" />
        <Text
          as="span"
          variant="caption-sm"
          weight="medium"
          tone="primary"
          className="whitespace-nowrap"
        >
          Connected
        </Text>
      </div>
    </ArtStage>
  );
}
