import { useState } from "react";
import { ScrollView, Text, View } from "react-native";
import { useSafeAreaInsets } from "react-native-safe-area-context";

import { ExpertAvatar } from "@/components/ExpertAvatar";
import { ExpertConnections } from "@/features/connections/components/ExpertConnections/ExpertConnections";
import { FileLibrary } from "@/features/files/components/FileLibrary";
import { createStyles, spacing, useColors } from "@/lib/theme";

import { ActivityTab } from "./ActivityTab";
import { NotificationsRow } from "./NotificationsRow";
import { PanelTopBar } from "./PanelTopBar";
import { PanelTabs, type PanelTab } from "./PanelTabs";

interface Props {
  sessionID: string;
  expertID: string;
  name: string;
  role: string | null;
  avatar: string | number | null;
  tint: string | null;
  isOpen: boolean;
  onClose: () => void;
  /** Puts text in the chat's composer and closes the panel. */
  onCompose: (text: string) => void;
}

/** The panel in an expert's chat: who they are, what they do, their files and connections. */
export function ExpertPanel({
  sessionID,
  expertID,
  name,
  role,
  avatar,
  tint,
  isOpen,
  onClose,
  onCompose,
}: Props) {
  const [tab, setTab] = useState<PanelTab>("activity");
  const insets = useSafeAreaInsets();
  const styles = useStyles();
  const colors = useColors();

  return (
    <ScrollView
      contentContainerStyle={[
        styles.content,
        { paddingTop: insets.top + spacing.xs, paddingBottom: insets.bottom + spacing.xl },
      ]}
    >
      <PanelTopBar
        sessionID={sessionID}
        expertID={expertID}
        expertName={name}
        onClose={onClose}
      />
      <View style={styles.identity}>
        <ExpertAvatar
          name={name}
          source={avatar}
          size={76}
          tint={tint}
          background={colors.panelCard}
        />
        <Text accessibilityRole="header" numberOfLines={1} style={styles.name}>
          {name}
        </Text>
        {role ? (
          <Text numberOfLines={1} style={styles.role}>
            {role}
          </Text>
        ) : null}
      </View>
      <NotificationsRow expertID={expertID} expertName={name} isOpen={isOpen} />
      <PanelTabs selected={tab} onSelect={setTab} />
      {tab === "activity" ? (
        <ActivityTab
          expertID={expertID}
          expertName={name}
          isOpen={isOpen}
          onCompose={onCompose}
        />
      ) : null}
      {tab === "library" ? (
        <FileLibrary
          sessionID={sessionID}
          expert={{ id: expertID, name }}
          isOpen={isOpen}
        />
      ) : null}
      {tab === "connections" ? (
        <ExpertConnections
          sessionID={sessionID}
          expertID={expertID}
          expertName={name}
          isOpen={isOpen}
        />
      ) : null}
    </ScrollView>
  );
}

const useStyles = createStyles((colors) => ({
  content: { gap: spacing.xl, paddingHorizontal: spacing.sm },
  identity: { alignItems: "center", gap: spacing.xs, marginTop: -spacing.sm },
  name: {
    fontSize: 20,
    lineHeight: 26,
    fontWeight: "600",
    color: colors.text,
    marginTop: spacing.sm,
  },
  role: { fontSize: 13, lineHeight: 18, color: colors.textTertiary },
}));
