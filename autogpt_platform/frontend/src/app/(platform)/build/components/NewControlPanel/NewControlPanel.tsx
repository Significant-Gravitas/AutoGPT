import { cn } from "@/lib/utils";
import { memo } from "react";
import { BlockMenu } from "./NewBlockMenu/BlockMenu/BlockMenu";
import { Separator } from "@/components/atoms/Separator/Separator";
import { NewSaveControl } from "./NewSaveControl/NewSaveControl";
import { GraphSearchMenu } from "./NewSearchGraph/GraphMenu/GraphMenu";
import { OpenWorkflowMenu } from "./OpenWorkflowMenu/OpenWorkflowMenu";
import { UndoRedoButtons } from "./UndoRedoButtons";
import { useGraphSearchShortcut } from "./useGraphSearchShortcut";

interface Props {
  isReadOnly?: boolean;
}

export const NewControlPanel = memo(function NewControlPanel({
  isReadOnly = false,
}: Props) {
  useGraphSearchShortcut();

  return (
    <section
      className={cn(
        "absolute top-10 left-4 z-raised overflow-hidden rounded-2xl border-none bg-surface p-0 shadow",
      )}
    >
      <div className="flex flex-col items-center justify-center rounded-2xl p-0">
        {isReadOnly ? (
          <GraphSearchMenu />
        ) : (
          <>
            <BlockMenu />
            <Separator />
            <OpenWorkflowMenu />
            <Separator />
            <GraphSearchMenu />
            <Separator />
            <NewSaveControl />
            <Separator />
            <UndoRedoButtons />
          </>
        )}
      </div>
    </section>
  );
});

export default NewControlPanel;
