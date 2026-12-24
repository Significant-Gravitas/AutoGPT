import { View } from "react-native";

import { createStyles, spacing } from "@/lib/theme";

import { ChartBlockView } from "./components/ChartBlockView";
import { GalleryBlockView } from "./components/GalleryBlockView";
import { OptionsBlockView } from "./components/OptionsBlockView/OptionsBlockView";
import { StatsBlockView } from "./components/StatsBlockView";
import { TableBlockView } from "./components/TableBlockView";
import { TimelineBlockView } from "./components/TimelineBlockView";
import { WorkflowDiagramBlockView } from "./components/WorkflowDiagramBlockView";
import type { UIBlock } from "./helpers";

interface Props {
  blocks: UIBlock[];
  /** Text of the message after the cards, or null while they are the last thing in the chat. */
  replyText: string | null;
  isBusy: boolean;
  onSend: (text: string) => boolean;
}

/** The cards Otto drew for an answer, in our own components: the server sends data, never code. */
export function VisualAnswer({ blocks, replyText, isBusy, onSend }: Props) {
  const styles = useStyles();
  return (
    <View style={styles.blocks}>
      {blocks.map((block, index) => {
        switch (block.type) {
          case "stats":
            return <StatsBlockView key={index} block={block} />;
          case "chart":
            return <ChartBlockView key={index} block={block} />;
          case "workflow_diagram":
            return <WorkflowDiagramBlockView key={index} block={block} />;
          case "gallery":
            return <GalleryBlockView key={index} block={block} />;
          case "timeline":
            return <TimelineBlockView key={index} block={block} />;
          case "options":
            return (
              <OptionsBlockView
                key={index}
                block={block}
                replyText={replyText}
                isBusy={isBusy}
                onSend={onSend}
              />
            );
          case "table":
            return <TableBlockView key={index} block={block} />;
        }
      })}
    </View>
  );
}

const useStyles = createStyles(() => ({
  blocks: { gap: spacing.md, marginVertical: spacing.xs },
}));
