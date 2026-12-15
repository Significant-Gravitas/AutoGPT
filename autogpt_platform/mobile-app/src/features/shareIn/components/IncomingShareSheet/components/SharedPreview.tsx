import { Text, View } from "react-native";

import type { Attachment } from "@/features/chat/attachmentHelpers";
import { AttachmentChips } from "@/features/chat/components/AttachmentChips";
import { createStyles, radius, spacing, type } from "@/lib/theme";

interface Props {
  text: string | null;
  attachments: Attachment[];
}

/** What came from the other app: the link or text, or the files. */
export function SharedPreview({ text, attachments }: Props) {
  const styles = useStyles();
  if (attachments.length > 0) return <AttachmentChips attachments={attachments} />;
  if (!text) return null;
  return (
    <View style={styles.card}>
      <Text numberOfLines={4} style={styles.text}>
        {text}
      </Text>
    </View>
  );
}

const useStyles = createStyles((colors) => ({
  card: {
    padding: spacing.md,
    borderRadius: radius.md,
    backgroundColor: colors.surfaceRaised,
  },
  text: { ...type.small, color: colors.textSecondary },
}));
