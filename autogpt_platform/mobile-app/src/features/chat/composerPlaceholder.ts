/** The chat composer's prompt: by name once the chat knows who it is with. */
export function composerPlaceholder(name: string | null) {
  return name ? `Ask ${name} anything` : "Ask anything";
}
