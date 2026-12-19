import { ServerUserSeed } from "@/components/auth/ServerUserSeed";
import { getFirstRenderUser } from "@/lib/auth/server/getFirstRenderUser";
import { ReactNode, Suspense } from "react";
import { OnboardingPrefillProvider } from "./components/OnboardingPrefillProvider/OnboardingPrefillProvider";
import { WizardPlaceholder } from "./components/WizardPlaceholder";
import { readOnboardingPrefill } from "./server/readOnboardingPrefill";
import { PAYWALL_LAST_STEPS } from "./store";

export default async function OnboardingLayout({
  children,
}: {
  children: ReactNode;
}) {
  const user = await getFirstRenderUser();
  // Not awaited: the page's shell, and with it the page's code, goes out at
  // once, and the wizard follows in the same response when the reads answer.
  const prefill = user ? readOnboardingPrefill(user.id) : null;
  return (
    <div className="relative flex min-h-screen w-full flex-col bg-surface-hover">
      <ServerUserSeed user={user} />
      <main className="flex w-full flex-1 flex-col items-center justify-center">
        {prefill ? (
          <Suspense
            // The hosted wizard's dots before an access step joins.
            fallback={
              <WizardPlaceholder
                message="Loading your setup…"
                totalSteps={PAYWALL_LAST_STEPS.preparing - 1}
              />
            }
          >
            <OnboardingPrefillProvider prefill={prefill}>
              {children}
            </OnboardingPrefillProvider>
          </Suspense>
        ) : (
          children
        )}
      </main>
    </div>
  );
}
