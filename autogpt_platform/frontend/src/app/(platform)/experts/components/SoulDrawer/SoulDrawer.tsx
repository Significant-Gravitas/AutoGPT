"use client";

import { Expert } from "@/app/api/__generated__/models/expert";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { LockIcon } from "@hugeicons/core-free-icons";
import { environment } from "@/services/environment";
import { ExpertSidePanel } from "../ExpertSidePanel/ExpertSidePanel";
import { LearnedNotes } from "./components/LearnedNotes/LearnedNotes";
import { SoulForm } from "./SoulForm";
import { SoulSectionTitle } from "./SoulSectionTitle";
import type { KeptSoul } from "./useKeptSoul";
import { useSoulDrawer } from "./useSoulDrawer";

interface Props {
  expert: Expert | null;
  keptSoul?: KeptSoul;
  onClose: () => void;
}

export function SoulDrawer({ expert, keptSoul, onClose }: Props) {
  return (
    <ExpertSidePanel
      identity={
        expert
          ? {
              name: expert.name,
              avatarUrl: expert.avatar_url,
              color: expert.color,
            }
          : null
      }
      title={expert ? `${expert.name}'s Soul` : ""}
      panelId="soul"
      closeLabel="Close Soul panel"
      onClose={onClose}
    >
      {expert ? (
        <SoulPanelBody expert={expert} keptSoul={keptSoul} onClose={onClose} />
      ) : null}
    </ExpertSidePanel>
  );
}

interface BodyProps {
  expert: Expert;
  keptSoul?: KeptSoul;
  onClose: () => void;
}

function SoulPanelBody({ expert, keptSoul, onClose }: BodyProps) {
  const form = useSoulDrawer({ expert, keptSoul, onClose });
  return (
    <SoulForm {...form}>
      {environment.isGraphMemoryAvailable() ? (
        <LearnedNotes expertId={expert.id} />
      ) : null}
      <ProtectedRules rules={expert.protected_soul_rules} />
    </SoulForm>
  );
}

function ProtectedRules({ rules }: { rules: string[] }) {
  return (
    <section className="border-t border-border-base pt-6">
      <div className="mb-3 flex items-center gap-2">
        <span className="flex text-foreground-tertiary">
          <Icon icon={LockIcon} size={16} />
        </span>
        <SoulSectionTitle>Protected rules</SoulSectionTitle>
      </div>
      <div className="space-y-2 rounded-xl bg-surface-muted p-4">
        {rules.map((rule) => (
          <div key={rule} className="flex gap-2 text-foreground-secondary">
            <Icon icon={LockIcon} size={14} className="mt-0.5 shrink-0" />
            <Text variant="body" leading="5" as="span" tone="secondary">
              {rule}
            </Text>
          </div>
        ))}
      </div>
      <Text variant="small" tone="muted" className="mt-3">
        These rules are part of every expert&apos;s soul and cannot be edited.
      </Text>
    </section>
  );
}
