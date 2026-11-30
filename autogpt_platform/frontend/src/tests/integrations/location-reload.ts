/**
 * Replaces `window.location.reload` with `reload`, and returns the function
 * that puts the real one back. happy-dom defines `reload` on `Location`'s
 * prototype, so the stub is an own property: restoring it means deleting that
 * property, since there is no own descriptor to put back.
 */
export function stubLocationReload(reload: () => void): () => void {
  const own = Object.getOwnPropertyDescriptor(window.location, "reload");
  Object.defineProperty(window.location, "reload", {
    configurable: true,
    value: reload,
  });
  return function restoreLocationReload() {
    if (own) Object.defineProperty(window.location, "reload", own);
    else Reflect.deleteProperty(window.location, "reload");
  };
}
