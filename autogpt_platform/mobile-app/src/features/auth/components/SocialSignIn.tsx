import * as AppleAuthentication from "expo-apple-authentication";
import { StyleSheet, Text, View } from "react-native";

import { Button } from "@/components/Button";
import type { SocialProvider } from "@/lib/auth/sessionHelpers";
import { createStyles, spacing, type, useScheme } from "@/lib/theme";

import type { SignInMethod } from "../helpers";
import { GoogleLogo } from "./GoogleLogo";
import { MicrosoftLogo } from "./MicrosoftLogo";

const BUTTON_HEIGHT = 46;

interface Props {
  showApple: boolean;
  showGoogle: boolean;
  showMicrosoft: boolean;
  pending: SignInMethod | null;
  onContinue: (provider: SocialProvider) => void;
}

export function SocialSignIn({
  showApple,
  showGoogle,
  showMicrosoft,
  pending,
  onContinue,
}: Props) {
  const styles = useStyles();
  const scheme = useScheme();
  if (!showApple && !showGoogle && !showMicrosoft) return null;

  return (
    <>
      <View style={styles.divider} accessibilityElementsHidden>
        <View style={styles.rule} />
        <Text style={styles.or}>or</Text>
        <View style={styles.rule} />
      </View>
      {showApple ? (
        // Apple's own button, as its guidelines ask; it can't show a spinner
        // or be disabled, so the screen ignores presses while one runs.
        <AppleAuthentication.AppleAuthenticationButton
          buttonType={AppleAuthentication.AppleAuthenticationButtonType.CONTINUE}
          buttonStyle={
            scheme === "dark"
              ? AppleAuthentication.AppleAuthenticationButtonStyle.WHITE
              : AppleAuthentication.AppleAuthenticationButtonStyle.BLACK
          }
          cornerRadius={BUTTON_HEIGHT / 2}
          onPress={() => onContinue("apple")}
          style={[styles.apple, pending !== null && styles.busy]}
        />
      ) : null}
      {showGoogle ? (
        <Button
          label="Continue with Google"
          variant="secondary"
          leading={<GoogleLogo />}
          onPress={() => onContinue("google")}
          isLoading={pending === "google"}
          disabled={pending !== null && pending !== "google"}
          fullWidth
        />
      ) : null}
      {showMicrosoft ? (
        <Button
          label="Continue with Microsoft"
          variant="secondary"
          leading={<MicrosoftLogo />}
          onPress={() => onContinue("microsoft")}
          isLoading={pending === "microsoft"}
          disabled={pending !== null && pending !== "microsoft"}
          fullWidth
        />
      ) : null}
    </>
  );
}

const useStyles = createStyles((colors) => ({
  divider: {
    alignSelf: "stretch",
    flexDirection: "row",
    alignItems: "center",
    gap: spacing.md,
    marginVertical: spacing.xs,
  },
  rule: {
    flex: 1,
    height: StyleSheet.hairlineWidth,
    backgroundColor: colors.border,
  },
  or: {
    ...type.small,
    color: colors.textTertiary,
  },
  apple: {
    alignSelf: "stretch",
    height: BUTTON_HEIGHT,
  },
  busy: { opacity: 0.6 },
}));
