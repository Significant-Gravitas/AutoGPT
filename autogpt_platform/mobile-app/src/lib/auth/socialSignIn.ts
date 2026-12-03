import * as AppleAuthentication from "expo-apple-authentication";
import Constants, { ExecutionEnvironment } from "expo-constants";
import * as Crypto from "expo-crypto";
import * as WebBrowser from "expo-web-browser";
import { Platform } from "react-native";

import { requestWithin } from "@/lib/deadline";
import {
  GOOGLE_IOS_CLIENT_ID,
  GOOGLE_WEB_CLIENT_ID,
  MICROSOFT_CLIENT_ID,
} from "@/lib/env";

import {
  base64URL,
  MICROSOFT_REDIRECT_URI,
  MICROSOFT_TOKEN_URL,
  microsoftAuthorizeURL,
  microsoftTokenRequest,
  parseMicrosoftReturn,
  readIDToken,
} from "./microsoftHelpers";
import { signInWithIdToken } from "./nativeSession";
import {
  appleIdTokenSignIn,
  PROVIDER_ERROR_CODE,
  type SignInFailure,
} from "./sessionHelpers";

/** Signed in (null), refused (why), or closed by the person ("cancelled"). */
export type SocialSignInResult = SignInFailure | null | "cancelled";

const PROVIDER_ERROR: SignInFailure = { status: 0, code: PROVIDER_ERROR_CODE };

// Past this the swap is dropped, so a stalled answer can't hold the login
// screen.
const MICROSOFT_TOKEN_TIMEOUT_MS = 15_000;

// Expo Go has no Google module, and Apple issues its tokens to Expo Go
// rather than to this app, so the server would refuse them.
const isExpoGo =
  Constants.executionEnvironment === ExecutionEnvironment.StoreClient;

export const canSignInWithApple = Platform.OS === "ios" && !isExpoGo;

// iOS needs a Google client of its own.
export const canSignInWithGoogle =
  !!GOOGLE_WEB_CLIENT_ID &&
  !isExpoGo &&
  (Platform.OS === "android" ||
    (Platform.OS === "ios" && !!GOOGLE_IOS_CLIENT_ID));

// Expo Go comes back to its own scheme, which the Microsoft client doesn't list.
export const canSignInWithMicrosoft = !!MICROSOFT_CLIENT_ID && !isExpoGo;

/**
 * Apple's sheet, then the auth service. Apple signs a hash of the nonce into
 * its token, and the server checks the nonce against it, so a stolen token
 * can't be replayed.
 */
export async function signInWithApple(): Promise<SocialSignInResult> {
  const nonce = Crypto.randomUUID();
  let credential: AppleAuthentication.AppleAuthenticationCredential;
  try {
    credential = await AppleAuthentication.signInAsync({
      requestedScopes: [
        AppleAuthentication.AppleAuthenticationScope.FULL_NAME,
        AppleAuthentication.AppleAuthenticationScope.EMAIL,
      ],
      nonce: await Crypto.digestStringAsync(
        Crypto.CryptoDigestAlgorithm.SHA256,
        nonce,
      ),
    });
  } catch (error) {
    if (codeOf(error) === "ERR_REQUEST_CANCELED") return "cancelled";
    return PROVIDER_ERROR;
  }
  if (!credential.identityToken) return PROVIDER_ERROR;
  return signInWithIdToken(
    "apple",
    appleIdTokenSignIn(credential.identityToken, nonce, credential.fullName),
  );
}

/**
 * Google's account picker, then the auth service. The token is issued to the
 * web client, so the server verifies it as it does the web's own sign-ins.
 */
export async function signInWithGoogle(): Promise<SocialSignInResult> {
  // Loaded on first use: importing it needs native code Expo Go doesn't have.
  let google: typeof import("@react-native-google-signin/google-signin");
  try {
    google = await import("@react-native-google-signin/google-signin");
    google.GoogleSignin.configure({
      webClientId: GOOGLE_WEB_CLIENT_ID,
      iosClientId: GOOGLE_IOS_CLIENT_ID || undefined,
    });
  } catch {
    return PROVIDER_ERROR;
  }
  const { GoogleSignin, isErrorWithCode, statusCodes } = google;
  let idToken: string | null;
  try {
    await GoogleSignin.hasPlayServices({ showPlayServicesUpdateDialog: true });
    const response = await GoogleSignin.signIn();
    if (response.type === "cancelled") return "cancelled";
    idToken = response.data.idToken;
  } catch (error) {
    if (
      isErrorWithCode(error) &&
      (error.code === statusCodes.SIGN_IN_CANCELLED ||
        error.code === statusCodes.IN_PROGRESS)
    ) {
      return "cancelled";
    }
    return PROVIDER_ERROR;
  } finally {
    // The app keeps no Google session, so the next sign-in asks for an
    // account again.
    GoogleSignin.signOut().catch(() => undefined);
  }
  if (!idToken) return PROVIDER_ERROR;
  return signInWithIdToken("google", { token: idToken });
}

/**
 * Microsoft's sign-in page in the browser sheet, then the auth service. The
 * app swaps the code itself (PKCE, no secret) with its own Microsoft client,
 * the only one the server takes an app's token from. Microsoft signs a hash
 * of the nonce into the token, as Apple does.
 */
export async function signInWithMicrosoft(): Promise<SocialSignInResult> {
  const state = Crypto.randomUUID();
  const nonce = Crypto.randomUUID();
  // Two UUIDs: 72 characters PKCE allows, from the phone's secure random.
  const codeVerifier = `${Crypto.randomUUID()}${Crypto.randomUUID()}`;
  const loginURL = microsoftAuthorizeURL({
    clientID: MICROSOFT_CLIENT_ID,
    state,
    nonceHash: await Crypto.digestStringAsync(
      Crypto.CryptoDigestAlgorithm.SHA256,
      nonce,
    ),
    codeChallenge: base64URL(
      await Crypto.digestStringAsync(
        Crypto.CryptoDigestAlgorithm.SHA256,
        codeVerifier,
        { encoding: Crypto.CryptoEncoding.BASE64 },
      ),
    ),
  });
  let result: WebBrowser.WebBrowserAuthSessionResult;
  try {
    result = await WebBrowser.openAuthSessionAsync(
      loginURL,
      MICROSOFT_REDIRECT_URI,
      // No shared cookies, so the sheet asks no "wants to sign in" question
      // on iOS and leaves no Microsoft session behind.
      { preferEphemeralSession: true },
    );
  } catch {
    return PROVIDER_ERROR;
  }
  if (result.type !== "success") return "cancelled";
  const returned = parseMicrosoftReturn(result.url, state);
  if (returned === "cancelled") return "cancelled";
  if (!returned) return PROVIDER_ERROR;
  const idToken = await swapMicrosoftCode(returned.code, codeVerifier);
  if (!idToken) return PROVIDER_ERROR;
  return signInWithIdToken("microsoft", { token: idToken, nonce });
}

async function swapMicrosoftCode(code: string, codeVerifier: string) {
  try {
    return await requestWithin(MICROSOFT_TOKEN_TIMEOUT_MS, async (signal) => {
      const response = await fetch(MICROSOFT_TOKEN_URL, {
        method: "POST",
        headers: { "Content-Type": "application/x-www-form-urlencoded" },
        body: microsoftTokenRequest({
          clientID: MICROSOFT_CLIENT_ID,
          code,
          codeVerifier,
        }),
        signal,
      });
      if (!response.ok) return null;
      return readIDToken(await response.json());
    });
  } catch {
    return null;
  }
}

function codeOf(error: unknown) {
  return typeof error === "object" && error !== null && "code" in error
    ? error.code
    : undefined;
}
