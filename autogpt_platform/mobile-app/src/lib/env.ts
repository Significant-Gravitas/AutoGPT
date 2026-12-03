function withoutTrailingSlash(url: string) {
  return url.replace(/\/+$/, "");
}

export const FRONTEND_URL = withoutTrailingSlash(
  process.env.EXPO_PUBLIC_FRONTEND_URL || "http://localhost:3000",
);

export const API_URL = withoutTrailingSlash(
  process.env.EXPO_PUBLIC_API_URL || "http://localhost:8006",
);

// Google sign-in. The web client is the one the auth service verifies Google's
// tokens against (its AUTH_GOOGLE_CLIENT_ID); iOS also needs its own client in
// the same Google Cloud project. Without them the app offers no Google button.
export const GOOGLE_WEB_CLIENT_ID =
  process.env.EXPO_PUBLIC_GOOGLE_WEB_CLIENT_ID || "";

export const GOOGLE_IOS_CLIENT_ID =
  process.env.EXPO_PUBLIC_GOOGLE_IOS_CLIENT_ID || "";

// Microsoft sign-in: the web app's Microsoft client (the server's
// AUTH_MICROSOFT_CLIENT_ID), with the app's return address added to it.
// Without it the app offers no Microsoft button.
export const MICROSOFT_CLIENT_ID =
  process.env.EXPO_PUBLIC_MICROSOFT_CLIENT_ID || "";
