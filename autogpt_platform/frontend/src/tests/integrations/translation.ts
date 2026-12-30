export function translateText(
  element: HTMLElement,
  original: string,
  translated: string,
) {
  const walker = document.createTreeWalker(element, NodeFilter.SHOW_TEXT);
  while (walker.nextNode()) {
    const node = walker.currentNode;
    if (node.textContent !== original) continue;
    const replacement = document.createElement("font");
    replacement.textContent = translated;
    node.parentNode!.replaceChild(replacement, node);
    return replacement;
  }
  throw new Error(`Could not find text to translate: ${original}`);
}

// happy-dom (20.8.9) throws a plain DOMException where a browser's removeChild
// and insertBefore throw a NotFoundError for a node that isn't the parent's
// child. It sets no name or code to tell that case apart, so its message does.
export function throwNotFoundErrorsLikeBrowsers() {
  const { removeChild, insertBefore } = Node.prototype;
  Node.prototype.removeChild = function <T extends Node>(
    this: Node,
    ...args: [child: T]
  ): T {
    return nameNotFound(() => removeChild.apply(this, args) as T);
  };
  Node.prototype.insertBefore = function <T extends Node>(
    this: Node,
    ...args: [node: T, child: Node | null]
  ): T {
    return nameNotFound(() => insertBefore.apply(this, args) as T);
  };
}

function nameNotFound<T>(call: () => T): T {
  try {
    return call();
  } catch (error) {
    if (
      error instanceof DOMException &&
      error.message.includes("not a child of this node")
    ) {
      throw new DOMException(error.message, "NotFoundError");
    }
    throw error;
  }
}
