import { Text, View } from "react-native";

import { createStyles, spacing, type } from "@/lib/theme";

import { WorkspaceImage } from "../../ChatImage/components/WorkspaceImage";
import { chatImageSource } from "../../ChatImage/helpers";
import type { GalleryBlock } from "../helpers";
import { BlockCard } from "./BlockCard";

interface Props {
  block: GalleryBlock;
}

/** Images from the user's workspace, two to a row; a tap opens one full screen. */
export function GalleryBlockView({ block }: Props) {
  const styles = useStyles();
  return (
    <BlockCard title={block.title}>
      <View style={styles.grid}>
        {block.images.map((image, index) => {
          const source = chatImageSource(image.src);
          if (source?.kind !== "workspace") return null;
          return (
            <View key={index} style={styles.tile}>
              <WorkspaceImage fileID={source.fileID} label={image.caption} aspectRatio={1} />
              <Text style={styles.caption}>{image.caption}</Text>
            </View>
          );
        })}
      </View>
    </BlockCard>
  );
}

const useStyles = createStyles((colors) => ({
  grid: { flexDirection: "row", flexWrap: "wrap", gap: spacing.md },
  tile: { flexGrow: 1, flexBasis: "40%", maxWidth: "50%" },
  caption: { ...type.small, color: colors.textSecondary, marginTop: spacing.xs },
}));
