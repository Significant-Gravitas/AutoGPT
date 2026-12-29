import { Text } from "react-native";

import { useAuthedImage } from "@/features/files/useAuthedImage";
import { fileDownloadURL } from "@/lib/api/workspace";
import { createStyles, type } from "@/lib/theme";

import { InlineImage } from "./InlineImage";

interface Props {
  fileID: string;
  label: string;
  /** A fixed shape, such as a gallery's squares; otherwise the image's own. */
  aspectRatio?: number;
}

/** A file from the user's workspace, loaded with their token. */
export function WorkspaceImage({ fileID, label, aspectRatio }: Props) {
  const styles = useStyles();
  const { image, imageKey, isFailed, handleError } = useAuthedImage(fileDownloadURL(fileID));

  if (isFailed) {
    return <Text style={styles.failed}>{label || "Couldn't load this image."}</Text>;
  }
  return (
    <InlineImage
      source={image}
      sourceKey={imageKey}
      label={label}
      aspectRatio={aspectRatio}
      onError={handleError}
    />
  );
}

const useStyles = createStyles((colors) => ({
  failed: { ...type.body, color: colors.textSecondary },
}));
