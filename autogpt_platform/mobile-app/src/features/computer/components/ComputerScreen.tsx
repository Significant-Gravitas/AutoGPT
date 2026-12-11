import { Cancel01Icon, KeyboardIcon, TouchInteraction01Icon } from "@hugeicons/core-free-icons";
import { ActivityIndicator, StyleSheet, Text, View } from "react-native";
import { KeyboardAvoidingView } from "react-native-keyboard-controller";
import { useSafeAreaInsets } from "react-native-safe-area-context";
import { WebView } from "react-native-webview";

import { Button } from "@/components/Button";
import { IconButton } from "@/components/IconButton";
import { createStyles, spacing, type, useColors } from "@/lib/theme";

import { WATCH_STREAM_SCRIPT } from "../helpers";
import { useComputerViewer } from "../useComputerViewer";

interface Props {
  link: string;
  title: string;
  onClose: () => void;
}

export function ComputerScreen({ link, title, onClose }: Props) {
  const insets = useSafeAreaInsets();
  const styles = useStyles();
  const colors = useColors();
  const { attachScreen, ...viewer } = useComputerViewer(link);

  function statusText() {
    if (viewer.hasFailed) return null;
    return viewer.isControlling ? "You're in control" : "View only";
  }

  return (
    <View style={[styles.screen, { paddingTop: insets.top, paddingBottom: insets.bottom }]}>
      {/* The footer rides above the keyboard, so "I'm done" stays in reach while typing. */}
      <KeyboardAvoidingView behavior="padding" style={styles.body}>
        <View style={styles.header}>
          <View style={styles.titles}>
            <Text accessibilityRole="header" numberOfLines={1} style={styles.title}>
              {title}
            </Text>
            {statusText() ? <Text style={styles.detail}>{statusText()}</Text> : null}
          </View>
          <IconButton icon={Cancel01Icon} label="Close" onPress={onClose} />
        </View>
        <View style={styles.stage}>
          {viewer.source && !viewer.hasFailed ? (
            <WebView
              ref={attachScreen}
              source={viewer.source}
              onShouldStartLoadWithRequest={viewer.handleShouldStartLoad}
              onLoadEnd={viewer.handleLoadEnd}
              onError={viewer.handleLoadFailed}
              onHttpError={viewer.handleLoadFailed}
              onContentProcessDidTerminate={viewer.handleLoadFailed}
              onRenderProcessGone={viewer.handleLoadFailed}
              injectedJavaScriptBeforeContentLoaded={WATCH_STREAM_SCRIPT}
              onMessage={viewer.handleMessage}
              incognito
              cacheEnabled={false}
              cacheMode="LOAD_NO_CACHE"
              setSupportMultipleWindows={false}
              javaScriptCanOpenWindowsAutomatically={false}
              allowsLinkPreview={false}
              keyboardDisplayRequiresUserAction={false}
              accessibilityElementsHidden={!viewer.isControlling}
              importantForAccessibility={viewer.isControlling ? "auto" : "no-hide-descendants"}
              style={styles.web}
            />
          ) : null}
          {!viewer.isControlling && !viewer.hasFailed ? (
            <View accessibilityLabel="Live screen, view only" style={StyleSheet.absoluteFill} />
          ) : null}
          {viewer.isLoading ? (
            <View style={styles.centered}>
              <ActivityIndicator color={colors.textTertiary} />
            </View>
          ) : null}
          {viewer.hasFailed ? (
            <View style={styles.centered}>
              <Text style={styles.message}>This screen is no longer live.</Text>
              <Button label="Close" onPress={onClose} variant="secondary" size="small" />
            </View>
          ) : null}
        </View>
        {viewer.hasFailed ? null : (
          <View style={styles.footer}>
            {viewer.isControlling ? (
              <>
                <Button
                  label="Keyboard"
                  leadingIcon={KeyboardIcon}
                  onPress={viewer.showKeyboard}
                  variant="secondary"
                />
                <Button label="I'm done" onPress={viewer.handBack} />
              </>
            ) : (
              <Button
                label="Take control"
                leadingIcon={TouchInteraction01Icon}
                onPress={viewer.takeControl}
                disabled={viewer.isLoading}
              />
            )}
          </View>
        )}
      </KeyboardAvoidingView>
    </View>
  );
}

const useStyles = createStyles((colors) => ({
  screen: { flex: 1, backgroundColor: colors.background },
  body: { flex: 1 },
  header: {
    flexDirection: "row",
    alignItems: "center",
    gap: spacing.xs,
    paddingLeft: spacing.lg,
    paddingRight: spacing.sm,
    paddingVertical: spacing.sm,
  },
  titles: { flex: 1, minWidth: 0 },
  title: { fontSize: 16, lineHeight: 21, fontWeight: "600", color: colors.text },
  detail: { fontSize: 12.5, lineHeight: 16, color: colors.textTertiary },
  stage: { flex: 1, backgroundColor: colors.surfaceRaised },
  web: { flex: 1, backgroundColor: "transparent" },
  centered: {
    position: "absolute",
    top: 0,
    left: 0,
    right: 0,
    bottom: 0,
    alignItems: "center",
    justifyContent: "center",
    gap: spacing.md,
    paddingHorizontal: spacing.xl,
  },
  message: { ...type.body, color: colors.textSecondary, textAlign: "center" },
  footer: {
    flexDirection: "row",
    justifyContent: "center",
    gap: spacing.sm,
    paddingHorizontal: spacing.lg,
    paddingVertical: spacing.md,
  },
}));
