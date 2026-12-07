import { File02Icon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";
import { ArtBar, ArtStage } from "./PanelArt";

const PAGE_CLASS =
  "absolute top-7 h-44 w-32 rounded-xl bg-surface p-3 transition-transform duration-slow ease-out motion-reduce:transition-none";

/** A loose pile of documents: two pages behind, and on top the one the
 *  picture is about, with its name and a chart on it. */
export function FilesArt() {
  return (
    <ArtStage>
      <div
        className={cn(
          PAGE_CLASS,
          "left-6 -rotate-6 shadow-sm group-hover:-translate-x-1.5 group-hover:-rotate-[9deg]",
        )}
      >
        <div className="flex flex-col gap-1.5">
          <ArtBar strong className="w-12" />
          <ArtBar className="w-20" />
          <ArtBar className="w-16" />
        </div>
      </div>
      <div
        className={cn(
          PAGE_CLASS,
          "right-6 rotate-6 shadow-sm group-hover:translate-x-1.5 group-hover:rotate-[9deg]",
        )}
      >
        <div className="flex flex-col items-end gap-1.5">
          <ArtBar strong className="w-10" />
          <ArtBar className="w-16" />
          <span className="mt-1 block h-10 w-full rounded-md bg-pink/15" />
        </div>
      </div>
      <div
        className={cn(
          PAGE_CLASS,
          "top-4 left-1/2 flex -translate-x-1/2 flex-col gap-3 shadow-lg group-hover:-translate-y-1",
        )}
      >
        <div className="flex items-center gap-2">
          <span className="flex size-6 shrink-0 items-center justify-center rounded-md bg-sky/15">
            <Icon icon={File02Icon} size={14} tone="info" />
          </span>
          <Text
            as="span"
            variant="caption-sm"
            weight="semibold"
            tone="primary"
            className="whitespace-nowrap"
          >
            Q3 report
          </Text>
        </div>
        <div className="flex flex-col gap-1.5">
          <ArtBar strong className="w-full" />
          <ArtBar className="w-20" />
          <ArtBar className="w-24" />
        </div>
        <div className="flex h-14 items-end gap-1.5">
          <span className="h-5 flex-1 rounded-sm bg-surface-active" />
          <span className="h-8 flex-1 rounded-sm bg-surface-active" />
          <span className="h-6 flex-1 rounded-sm bg-yellow/50" />
          <span className="h-11 flex-1 rounded-sm bg-surface-active" />
          <span className="h-14 flex-1 rounded-sm bg-sky/45" />
        </div>
      </div>
    </ArtStage>
  );
}
