import { useNavigation } from "expo-router";
import { RefreshControl, ScrollView, Text, View } from "react-native";
import { KeyboardAvoidingView } from "react-native-keyboard-controller";

import { ScreenHeader } from "@/components/ScreenHeader";
import { Composer } from "@/features/chat/components/Composer";
import type { DictationShortcut } from "@/features/chat/useDictation";
import { HomeRows } from "@/features/home/components/HomeRows";
import { HomeViewed } from "@/features/home/components/HomeViewed";
import { RecipientPicker } from "@/features/home/components/RecipientPicker";
import { useHomeScreen } from "@/features/home/useHomeScreen";
import { takeHeldDictation } from "@/features/promptLink/heldPrompt";
import { UsageDataSheet } from "@/features/settings/components/UsageDataSheet";
import { createStyles, spacing, type, useColors } from "@/lib/theme";

export default function HomeScreen() {
  const home = useHomeScreen();
  const navigation = useNavigation();
  const draft = home.draft;
  const styles = useStyles();
  const colors = useColors();

  function takeDictationShortcut(): DictationShortcut | undefined {
    const expiresAt = draft?.linkID !== undefined ? takeHeldDictation(draft.linkID) : undefined;
    if (expiresAt === undefined) return undefined;
    return {
      expiresAt,
      isFocused: () => navigation.isFocused(),
      onBlur: (listener) => navigation.addListener("blur", listener),
    };
  }

  function handleSend(text: string) {
    void home.submit(text);
  }

  function handleAttach() {
    void home.files.attach();
  }

  function handleRefresh() {
    void home.refresh();
  }

  return (
    <View style={styles.screen}>
      <ScreenHeader
        menuVariant="icon"
        center={
          <RecipientPicker
            experts={home.experts}
            selected={home.selected}
            onSelect={home.select}
          />
        }
      />
      <KeyboardAvoidingView behavior="padding" style={styles.body}>
        <ScrollView
          style={styles.body}
          contentContainerStyle={styles.content}
          keyboardShouldPersistTaps="handled"
          refreshControl={
            <RefreshControl
              refreshing={home.isRefreshing}
              onRefresh={handleRefresh}
              tintColor={colors.textTertiary}
            />
          }
        >
          <HomeRows
            key={home.selected?.id ?? "otto"}
            rows={home.rows}
            onPick={handleSend}
          />
        </ScrollView>
        {home.error || home.files.message ? (
          <Text accessibilityLiveRegion="polite" style={styles.error}>
            {home.error ?? home.files.message}
          </Text>
        ) : null}
        <Composer
          key={draft?.key ?? "home"}
          initialText={draft?.text}
          takeDictationShortcut={takeDictationShortcut}
          onSend={home.submit}
          isDisabled={home.isStarting}
          isSendDisabled={home.isResolvingRecipient}
          placeholder={home.placeholder}
          onAttach={handleAttach}
          attachments={home.files.attachments}
          onRemoveAttachment={home.files.remove}
          onRetryAttachment={home.files.retry}
        />
      </KeyboardAvoidingView>
      {home.hasDashboard ? <HomeViewed /> : null}
      {home.asksConsent ? <UsageDataSheet onAnswer={home.answerConsent} /> : null}
    </View>
  );
}

const useStyles = createStyles((colors) => ({
  screen: { flex: 1, backgroundColor: colors.background },
  body: { flex: 1 },
  content: {
    flexGrow: 1,
    justifyContent: "flex-end",
    paddingHorizontal: spacing.xl,
    paddingBottom: spacing.md,
  },
  error: {
    ...type.small,
    color: colors.error,
    paddingHorizontal: spacing.xl,
    paddingBottom: spacing.sm,
  },
}));
