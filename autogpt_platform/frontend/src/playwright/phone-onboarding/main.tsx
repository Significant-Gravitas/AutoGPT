import { useState, type ReactNode } from "react";
import { createRoot } from "react-dom/client";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import type { UIDataTypes, UIMessage, UITools } from "ai";
import { StepIndicator } from "@/app/(no-navbar)/onboarding/components/StepIndicator";
import { InterviewChat } from "@/app/(no-navbar)/onboarding/steps/InterviewStep/components/InterviewChat";
import { IntroStep } from "@/app/(no-navbar)/onboarding/steps/IntroStep/IntroStep";
import { Input } from "@/components/atoms/Input/Input";
import { TooltipProvider } from "@/components/atoms/Tooltip/BaseTooltip";
import { cn } from "@/lib/utils";
import "@/app/globals.css";

type ChatMessage = UIMessage<unknown, UIDataTypes, UITools>;

const QUESTION =
  "Hi, I'm Otto, an AI. What do you do, and what does your business or project look like?";

declare global {
  interface Window {
    // The server's copy of the chat arrives.
    handOver?: () => void;
  }
}

const queryClient = new QueryClient();

function textMessage(
  id: string,
  role: ChatMessage["role"],
  text: string,
): ChatMessage {
  return { id, role, parts: [{ type: "text", text }] };
}

/** The onboarding page's own frame around a step (layout.tsx and page.tsx),
 *  whose first step has less room above it on a phone. */
function Frame({
  isFirstStep,
  children,
}: {
  isFirstStep: boolean;
  children: ReactNode;
}) {
  return (
    <div className="relative flex min-h-dvh w-full flex-col bg-surface-hover">
      <main className="flex w-full flex-1 flex-col items-center justify-center">
        <div className="flex min-h-svh w-full flex-col items-center">
          <div
            className={cn(
              "flex w-full min-w-0 flex-1 items-center justify-center pt-16 pb-8",
              isFirstStep && "max-md:pt-8",
            )}
          >
            {children}
          </div>
          <div className="pb-8">
            <StepIndicator totalSteps={5} currentStep={4} />
          </div>
        </div>
      </main>
    </div>
  );
}

function Interview({ isOpening = false }: { isOpening?: boolean }) {
  const [isHeld, setIsHeld] = useState(isOpening);
  const [messages, setMessages] = useState([
    textMessage("question", "assistant", QUESTION),
  ]);
  window.handOver = () => {
    setIsHeld(false);
    setMessages([textMessage("stored-question", "assistant", QUESTION)]);
  };
  const answers = messages.filter((message) => message.role === "user");

  async function answer(text: string) {
    setMessages((sent) => [
      ...sent,
      textMessage(`answer-${sent.length}`, "user", text),
      textMessage(
        `reply-${sent.length}`,
        "assistant",
        "Got it. Where does most of your week go right now?",
      ),
    ]);
  }

  return (
    <div className="flex w-full max-w-2xl flex-col items-center gap-6 px-4">
      <InterviewChat
        draftKey="phone-onboarding-fixture"
        sessionId={isHeld ? null : "phone-onboarding-fixture"}
        isSendHeld={isHeld}
        messages={messages}
        status="ready"
        error={undefined}
        queuedMessages={[]}
        isHydrating={false}
        isTurnSettling={false}
        isTurnRunning={false}
        isOver={false}
        canFinishEarly={answers.length > 0}
        isLeaving={false}
        finishFailure={null}
        isNarrow
        meter={[]}
        isDetailsPending={false}
        startOver={null}
        endsBeside={false}
        onSend={answer}
        onStop={() => undefined}
        onAskToFinish={() => undefined}
        onFinish={async () => undefined}
      />
      <output aria-label="Answers sent" className="sr-only">
        {JSON.stringify(
          answers.map((message) =>
            message.parts.map((part) =>
              part.type === "text" ? part.text : "",
            ),
          ),
        )}
      </output>
    </div>
  );
}

const scene = new URLSearchParams(location.search).get("scene");

function Scene() {
  if (scene === "welcome") return <IntroStep slide="team" />;
  if (scene === "field") {
    return <Input id="email" label="Email" placeholder="name@company.com" />;
  }
  return <Interview isOpening={scene === "opening"} />;
}

createRoot(document.getElementById("root")!).render(
  <QueryClientProvider client={queryClient}>
    <TooltipProvider>
      <Frame isFirstStep={scene === "welcome"}>
        <Scene />
      </Frame>
    </TooltipProvider>
  </QueryClientProvider>,
);
