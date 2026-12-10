import { Redirect } from "expo-router";

/**
 * Where Microsoft's sign-in page returns to. The browser sheet hands that
 * address to the login screen, which finishes the sign-in; on Android the
 * app is opened with it too, and this sends it back there.
 */
export default function MicrosoftReturnScreen() {
  return <Redirect href="/login" />;
}
