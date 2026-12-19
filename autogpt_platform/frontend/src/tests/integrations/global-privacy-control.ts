// Stands in for a browser's Global Privacy Control setting
// (`navigator.globalPrivacyControl`). Call clearGlobalPrivacyControl in
// afterEach.

export function setGlobalPrivacyControl(on: boolean) {
  Object.defineProperty(window.navigator, "globalPrivacyControl", {
    configurable: true,
    value: on,
  });
}

export function clearGlobalPrivacyControl() {
  Reflect.deleteProperty(window.navigator, "globalPrivacyControl");
}
