import type { ConfigContext, ExpoConfig } from "expo/config";

// Google's iOS sign-in comes back to the app through its iOS client's
// reversed ID, which the build has to register. A build without that client
// leaves the plugin out, and the app offers no Google sign-in on iOS.
export default function appConfig({ config }: ConfigContext): ExpoConfig {
  const iosClientID = process.env.EXPO_PUBLIC_GOOGLE_IOS_CLIENT_ID;
  const plugins = config.plugins ?? [];
  return {
    ...config,
    name: config.name ?? "AutoGPT",
    slug: config.slug ?? "autogpt-mobile",
    plugins: iosClientID
      ? [
          ...plugins,
          [
            "@react-native-google-signin/google-signin",
            { iosUrlScheme: reversedClientID(iosClientID) },
          ],
        ]
      : plugins,
  };
}

// "123-abc.apps.googleusercontent.com" → "com.googleusercontent.apps.123-abc"
function reversedClientID(clientID: string) {
  return clientID.split(".").reverse().join(".");
}
