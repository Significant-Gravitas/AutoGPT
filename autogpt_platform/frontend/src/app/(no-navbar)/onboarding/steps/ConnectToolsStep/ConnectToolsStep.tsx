"use client";

import { ConnectToolsPanel } from "@/app/(platform)/copilot/components/ConnectToolsDialog/ConnectToolsPanel";
import { useOnboardingWizardStore } from "../../store";

export function ConnectToolsStep() {
  const nextStep = useOnboardingWizardStore((s) => s.nextStep);

  return (
    <div className="flex w-full max-w-[34rem] flex-col px-4">
      <div className="w-full overflow-hidden rounded-xl border border-border-base bg-surface shadow-sm">
        <ConnectToolsPanel
          onBack={nextStep}
          onNext={nextStep}
          backLabel="Skip for now"
          nextLabel="Continue"
          subtitle="Connect the tools from our conversation and your inbox so your team can get straight to work."
          surface="onboarding_step"
          closeOnEscape={false}
        />
      </div>
    </div>
  );
}
