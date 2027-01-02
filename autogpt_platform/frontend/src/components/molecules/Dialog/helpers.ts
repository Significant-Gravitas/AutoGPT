// Where a dialog gives focus back as it closes, best first: what had focus as
// it opened, then, for an item in a menu, the button that opened the menu,
// which is all that is left of it once the menu has closed.
export function getOpeners() {
  const openers: HTMLElement[] = [];
  if (typeof document === "undefined") return openers;
  let element = document.activeElement;
  while (
    element instanceof HTMLElement &&
    element !== document.body &&
    !openers.includes(element)
  ) {
    openers.push(element);
    element = getMenuButton(element);
  }
  return openers;
}

function getMenuButton(element: Element) {
  const id = element.closest('[role="menu"]')?.getAttribute("aria-labelledby");
  return id ? document.getElementById(id) : null;
}

// Only when focus would otherwise land on the page: focus that something else
// took as the dialog closed (an onClose that focused a field, a page it went
// to) stays where it is.
export function returnFocus(openers: HTMLElement[], event: Event) {
  if (!isFocusLost()) return;
  for (const opener of openers) {
    if (!opener.isConnected) continue;
    opener.focus({ preventScroll: true });
    if (document.activeElement === opener) {
      // Radix would focus its own trigger instead, which Dialog doesn't use
      event.preventDefault();
      return;
    }
  }
}

// On the page itself, or on something removed since, such as a button in the
// content that just closed
function isFocusLost() {
  const focused = document.activeElement;
  return !focused || focused === document.body || !focused.isConnected;
}

// Closing a message that lies over the dialog, or pressing its button, isn't a
// press outside the dialog.
export function isOnToast(event: Event) {
  return (
    event.target instanceof Element &&
    event.target.closest("[data-sonner-toaster]") !== null
  );
}
