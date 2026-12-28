import { InformationCircleIcon, PencilEdit02Icon } from "@hugeicons/core-free-icons";
import { useFocusEffect, useLocalSearchParams } from "expo-router";
import { ActivityIndicator, BackHandler, Text, View } from "react-native";
import { Drawer } from "react-native-drawer-layout";
import type { LegacyPanGesture } from "react-native-gesture-handler";

import { Button } from "@/components/Button";
import { IconButton } from "@/components/IconButton";
import { PageFrame } from "@/components/PageFrame";
import { FloatingHeader } from "@/components/FloatingHeader";
import { ChatIdentity } from "@/features/chat/components/ChatIdentity";
import { ChatThread } from "@/features/chat/components/ChatThread";
import { useChatScreen } from "@/features/chat/useChatScreen";
import { ExpertPanel } from "@/features/expertPanel/components/ExpertPanel";
import { FilesPanel } from "@/features/files/components/FilesPanel";
import { setForegroundPathname } from "@/features/push/pushSetup";
import { createStyles, spacing, type, useColors } from "@/lib/theme";

// A drag left in the open panel belongs to its rows, where it reveals Delete.
// The drawer builds its pan with the older API, which its types don't say.
function onlyDragRight<T>(pan: T) {
  (pan as LegacyPanGesture).activeOffsetX([-Number.MAX_SAFE_INTEGER, 5]);
  return pan;
}

export default function ChatScreen() {
  const { sessionId } = useLocalSearchParams<{ sessionId: string }>();
  const {
    sessionID,
    detail,
    isCached,
    isPending,
    refetch,
    expertID,
    identity,
    recipientName,
    newChat,
    isFilesOpen,
    openFiles,
    closeFiles,
    draft,
    compose,
    clearDraft,
  } = useChatScreen(sessionId);
  const styles = useStyles();
  const colors = useColors();
  const hasFiles = sessionID !== null && detail !== undefined;

  useFocusEffect(() => {
    setForegroundPathname(`/chat/${sessionId}`);
    return () => setForegroundPathname(null);
  });

  // The open panel covers the chat, so Android's back button closes it first.
  useFocusEffect(() => {
    if (!isFilesOpen) return;
    const backPress = BackHandler.addEventListener("hardwareBackPress", () => {
      closeFiles();
      return true;
    });
    return () => backPress.remove();
  });

  function handleRetry() {
    void refetch();
  }

  function renderBody() {
    // Data first: a failed background refetch must not unmount a live thread.
    if (sessionID && detail) {
      return (
        <ChatThread
          key={sessionID}
          sessionID={sessionID}
          detail={detail}
          isCached={isCached}
          recipientName={recipientName}
          draft={draft}
          onDraftSent={clearDraft}
        />
      );
    }
    if (isPending) {
      return (
        <View style={styles.center}>
          <ActivityIndicator color={colors.textTertiary} />
        </View>
      );
    }
    return (
      <View style={styles.center}>
        <Text style={styles.notice}>{"Couldn't open this chat."}</Text>
        {sessionID ? (
          <Button
            label="Try again"
            onPress={handleRetry}
            variant="secondary"
            size="small"
          />
        ) : null}
      </View>
    );
  }

  function renderIdentity() {
    if (identity) {
      return (
        <ChatIdentity
          name={identity.name}
          avatar={identity.avatar}
          tint={identity.tint}
          onPress={hasFiles ? openFiles : undefined}
          actionLabel={expertID ? "open details" : "open files"}
        />
      );
    }
    // The expert's name is still loading; the panel opens anyway.
    if (!hasFiles) return null;
    return (
      <IconButton
        icon={InformationCircleIcon}
        label={expertID ? "Open details" : "Open files"}
        onPress={openFiles}
        variant="floating"
      />
    );
  }

  function renderPanel() {
    if (!sessionID) return null;
    if (expertID) {
      return (
        <ExpertPanel
          // A fresh panel per expert, so a late reply for one never lands on another.
          key={expertID}
          sessionID={sessionID}
          expertID={expertID}
          name={identity?.name ?? "Expert"}
          role={identity?.role ?? null}
          avatar={identity?.avatar ?? null}
          tint={identity?.tint ?? null}
          isOpen={isFilesOpen}
          onClose={closeFiles}
          onCompose={compose}
        />
      );
    }
    return (
      <FilesPanel
        sessionID={sessionID}
        isOpen={isFilesOpen}
        onClose={closeFiles}
        onCompose={compose}
      />
    );
  }

  return (
    <Drawer
      open={isFilesOpen}
      onOpen={openFiles}
      onClose={closeFiles}
      drawerPosition="right"
      // Pushes the chat off screen, as the menu pushes it aside.
      drawerType="slide"
      // Closed, the app's menu owns the swipe and the name pill opens this panel;
      // open, it covers the chat, and a swipe right closes it.
      swipeEnabled={isFilesOpen}
      configureGestureHandler={onlyDragRight}
      overlayAccessibilityLabel={expertID ? "Close details" : "Close files"}
      // PageFrame draws the wash; this overlay only takes the closing tap.
      overlayStyle={styles.overlay}
      drawerStyle={styles.panel}
      style={styles.backdrop}
      renderDrawerContent={renderPanel}
    >
      <PageFrame>
        <View style={styles.screen}>
          {renderBody()}
          {/* After the body, so it floats over the thread. */}
          <FloatingHeader
            center={renderIdentity()}
            right={
              <IconButton
                icon={PencilEdit02Icon}
                label="New chat"
                onPress={newChat}
                variant="floating"
              />
            }
          />
        </View>
      </PageFrame>
    </Drawer>
  );
}

const useStyles = createStyles((colors) => ({
  screen: { flex: 1, backgroundColor: colors.background },
  // Opaque: the chat rests just off its edge, and its shadow would show here.
  panel: { width: "100%", backgroundColor: colors.panelBackground },
  overlay: { backgroundColor: "transparent" },
  backdrop: { backgroundColor: colors.panelBackground },
  center: {
    flex: 1,
    alignItems: "center",
    justifyContent: "center",
    gap: spacing.md,
    padding: spacing.xl,
  },
  notice: { ...type.body, color: colors.textSecondary, textAlign: "center" },
}));
