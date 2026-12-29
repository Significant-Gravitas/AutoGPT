import { ScrollView, Text } from "react-native";
import { useSafeAreaInsets } from "react-native-safe-area-context";

import { YourConnections } from "@/features/connections/components/YourConnections/YourConnections";
import { OttoRoutines } from "@/features/expertPanel/components/OttoRoutines";
import { PanelTopBar } from "@/features/expertPanel/components/PanelTopBar";
import { createStyles, spacing } from "@/lib/theme";

import { FileLibrary } from "./FileLibrary";

interface Props {
  sessionID: string;
  isOpen: boolean;
  onClose: () => void;
  /** Puts text in the chat's composer and closes the panel. */
  onCompose: (text: string) => void;
}

/** The panel in a chat with Otto: Otto's routines, files, then your connections. */
export function FilesPanel({ sessionID, isOpen, onClose, onCompose }: Props) {
  const insets = useSafeAreaInsets();
  const styles = useStyles();

  return (
    <ScrollView
      contentContainerStyle={[
        styles.content,
        { paddingTop: insets.top + spacing.xs, paddingBottom: insets.bottom + spacing.xl },
      ]}
    >
      <PanelTopBar sessionID={sessionID} expertID={null} onClose={onClose} />
      <OttoRoutines isOpen={isOpen} onCompose={onCompose} />
      <Text accessibilityRole="header" style={styles.title}>
        Files
      </Text>
      <FileLibrary sessionID={sessionID} expert={null} isOpen={isOpen} />
      <YourConnections sessionID={sessionID} isOpen={isOpen} />
    </ScrollView>
  );
}

const useStyles = createStyles((colors) => ({
  content: { gap: spacing.xl, paddingHorizontal: spacing.md },
  title: {
    fontSize: 20,
    lineHeight: 25,
    fontWeight: "700",
    letterSpacing: -0.2,
    color: colors.text,
    paddingHorizontal: spacing.xs,
    marginBottom: -14,
  },
}));
