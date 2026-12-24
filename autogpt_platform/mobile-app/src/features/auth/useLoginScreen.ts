import { useState } from "react";

import { signInWithEmail } from "@/lib/auth/nativeSession";
import {
  canSignInWithApple,
  canSignInWithGoogle,
  canSignInWithMicrosoft,
  signInWithApple,
  signInWithGoogle,
  signInWithMicrosoft,
  type SocialSignInResult,
} from "@/lib/auth/socialSignIn";
import { whenSignedOut } from "@/lib/session";

import { signInErrorCopy, type SignInMethod } from "./helpers";

const SOCIAL_SIGN_IN = {
  apple: signInWithApple,
  google: signInWithGoogle,
  microsoft: signInWithMicrosoft,
};

export function useLoginScreen() {
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [pending, setPending] = useState<SignInMethod | null>(null);

  const isSubmitting = pending !== null;
  const canSubmit =
    email.trim().length > 0 && password.length > 0 && !isSubmitting;

  async function run(
    method: SignInMethod,
    signIn: () => Promise<SocialSignInResult>,
  ) {
    setError(null);
    setPending(method);
    try {
      // The last sign-out clears the cache again when it ends, which would
      // take this sign-in's data with it.
      await whenSignedOut();
      const result = await signIn();
      if (result && result !== "cancelled") {
        setError(signInErrorCopy(result, method));
      }
    } catch {
      setError(signInErrorCopy(null, method));
    } finally {
      setPending(null);
    }
  }

  function submit() {
    if (!canSubmit) return;
    void run("email", () => signInWithEmail(email.trim(), password));
  }

  function continueWith(provider: keyof typeof SOCIAL_SIGN_IN) {
    if (isSubmitting) return;
    void run(provider, SOCIAL_SIGN_IN[provider]);
  }

  return {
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
  };
}
