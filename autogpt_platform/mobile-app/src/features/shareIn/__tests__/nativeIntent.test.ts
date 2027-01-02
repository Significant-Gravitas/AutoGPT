import { redirectSystemPath } from "@/app/+native-intent";

const SHARE = "autogpt-app://dataUrl=autogpt-appShareKey?nonce=1#weburl";

it("opens Home when a share starts the app, and stays put when the app is open", () => {
  expect(redirectSystemPath({ path: SHARE, initial: true })).toBe("/");
  expect(redirectSystemPath({ path: SHARE, initial: false })).toBeNull();
});

it("leaves every other link alone", () => {
  const link = "autogpt-app://integrations/oauth?code=1";
  expect(redirectSystemPath({ path: link, initial: false })).toBe(link);
});
