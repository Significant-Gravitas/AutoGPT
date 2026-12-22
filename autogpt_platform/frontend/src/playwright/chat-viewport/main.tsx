import { createRoot } from "react-dom/client";
import { ChatComposerFrame } from "@/app/(platform)/copilot/components/ChatContainer/components/ChatComposerFrame";
import { CopilotViewport } from "@/app/(platform)/copilot/components/CopilotViewport/CopilotViewport";
import { Text } from "@/components/atoms/Text/Text";
import "@/app/globals.css";

const MESSAGES = Array.from(
  { length: 60 },
  (_, index) => `Message ${index + 1}`,
);

/** An open chat as CopilotPage lays it out: the viewport shell, a thread that
 *  scrolls inside it, and the composer frame pinned under the thread. */
function Fixture() {
  return (
    <CopilotViewport>
      <div className="flex h-full w-full flex-row overflow-hidden">
        <div className="relative flex min-h-0 w-full flex-col bg-surface">
          <ol aria-label="Messages" className="min-h-0 flex-1 overflow-y-auto">
            {MESSAGES.map((message) => (
              <Text key={message} as="li" variant="body" className="px-4 py-3">
                {message}
              </Text>
            ))}
          </ol>
          <ChatComposerFrame>
            <textarea
              aria-label="Message"
              placeholder="What else can I help with?"
              className="h-24 w-full resize-none rounded-3xl border border-border-base bg-surface p-4"
            />
          </ChatComposerFrame>
        </div>
      </div>
    </CopilotViewport>
  );
}

const root = createRoot(document.getElementById("root")!);

/** Shows or removes the chat, as leaving the chat page and coming back does. */
function showChat(shown: boolean) {
  root.render(shown ? <Fixture /> : null);
}

showChat(true);
Object.assign(window, { showChat });
