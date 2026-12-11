import { Image } from "expo-image";
import {
  StyleSheet,
  Text,
  TextInput,
  View,
} from "react-native";
import { KeyboardAvoidingView } from "react-native-keyboard-controller";

import { Button } from "@/components/Button";
import { SocialSignIn } from "@/features/auth/components/SocialSignIn";
import { useLoginScreen } from "@/features/auth/useLoginScreen";
import { createStyles, radius, spacing, type, useColors } from "@/lib/theme";

const appIcon = require("../../assets/images/icon.png");

export default function LoginScreen() {
  const {
    email,
    setEmail,
    password,
    setPassword,
    error,
    pending,
    isSubmitting,
    canSubmit,
    submit,
    continueWith,
    canSignInWithApple,
    canSignInWithGoogle,
    canSignInWithMicrosoft,
  } = useLoginScreen();
  const styles = useStyles();
  const colors = useColors();

  return (
    <KeyboardAvoidingView
      behavior="padding"
      style={styles.screen}
    >
      <View style={styles.column}>
        <Image
          source={appIcon}
          style={styles.icon}
          accessibilityIgnoresInvertColors
        />
        <Text style={styles.title}>Sign in to AutoGPT</Text>
        <TextInput
          accessibilityLabel="Email"
          placeholder="Email"
          placeholderTextColor={colors.textTertiary}
          selectionColor={colors.brand}
          value={email}
          onChangeText={setEmail}
          keyboardType="email-address"
          autoCapitalize="none"
          autoCorrect={false}
          autoComplete="email"
          textContentType="username"
          editable={!isSubmitting}
          style={styles.input}
        />
        <TextInput
          accessibilityLabel="Password"
          placeholder="Password"
          placeholderTextColor={colors.textTertiary}
          selectionColor={colors.brand}
          value={password}
          onChangeText={setPassword}
          secureTextEntry
          autoComplete="current-password"
          textContentType="password"
          editable={!isSubmitting}
          style={styles.input}
        />
        {error ? (
          <Text accessibilityLiveRegion="polite" style={styles.error}>
            {error}
          </Text>
        ) : null}
        <Button
          label={pending === "email" ? "Signing in…" : "Sign in"}
          onPress={submit}
          isLoading={pending === "email"}
          disabled={!canSubmit && pending !== "email"}
          fullWidth
        />
        <SocialSignIn
          showApple={canSignInWithApple}
          showGoogle={canSignInWithGoogle}
          showMicrosoft={canSignInWithMicrosoft}
          pending={pending}
          onContinue={continueWith}
        />
        <Text style={styles.footer}>
          New here? Create your account at platform.agpt.co first.
        </Text>
      </View>
    </KeyboardAvoidingView>
  );
}

const useStyles = createStyles((colors) => ({
  screen: {
    flex: 1,
    justifyContent: "center",
    backgroundColor: colors.background,
  },
  column: {
    alignItems: "center",
    gap: spacing.md,
    paddingHorizontal: spacing.xl,
  },
  icon: {
    width: 64,
    height: 64,
    borderRadius: 16,
    marginBottom: spacing.sm,
  },
  title: {
    ...type.title,
    color: colors.text,
    textAlign: "center",
    marginBottom: spacing.md,
  },
  input: {
    ...type.body,
    alignSelf: "stretch",
    paddingHorizontal: spacing.lg,
    paddingVertical: spacing.md,
    borderRadius: radius.md,
    borderWidth: StyleSheet.hairlineWidth,
    borderColor: colors.border,
    backgroundColor: colors.surface,
    color: colors.text,
  },
  error: {
    ...type.small,
    alignSelf: "stretch",
    color: colors.error,
  },
  footer: {
    ...type.small,
    color: colors.textSecondary,
    textAlign: "center",
    marginTop: spacing.lg,
  },
}));
