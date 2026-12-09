"use client";

import { AiMagicIcon } from "@hugeicons/core-free-icons";
import type { ReactNode } from "react";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { formatProviderName } from "@/components/contextual/IntegrationsPanel/helpers";
import { IntegrationLogo } from "@/components/molecules/IntegrationLogo/IntegrationLogo";
import { StackSection } from "../../WorkspaceFileCards/components/StackSection";

interface Props {
  providers: string[];
  skills: string[];
}

/** The services and skills the chat used, one pill each: labels, not
 *  controls, so they take no hover or press. */
export function UsageTags({ providers, skills }: Props) {
  return (
    <>
      {providers.length > 0 && (
        <StackSection title="Integrations used" count={providers.length} plain>
          <TagList>
            {providers.map((provider) => (
              <Tag
                key={provider}
                icon={<IntegrationLogo provider={provider} size={14} />}
                label={formatProviderName(provider)}
              />
            ))}
          </TagList>
        </StackSection>
      )}
      {skills.length > 0 && (
        <StackSection title="Skills used" count={skills.length} plain>
          <TagList>
            {skills.map((skill) => (
              <Tag
                key={skill}
                icon={<Icon icon={AiMagicIcon} size={14} tone="muted" />}
                label={skill}
              />
            ))}
          </TagList>
        </StackSection>
      )}
    </>
  );
}

function TagList({ children }: { children: ReactNode }) {
  return <ul className="flex flex-wrap gap-1.5">{children}</ul>;
}

function Tag({ icon, label }: { icon: ReactNode; label: string }) {
  return (
    <li
      className="flex max-w-full min-w-0 items-center gap-1.5 rounded-pill border border-border-base bg-surface py-1 pr-3 pl-2"
      title={label}
    >
      <span className="flex shrink-0 items-center">{icon}</span>
      <Text as="span" variant="body" tone="secondary" className="truncate">
        {label}
      </Text>
    </li>
  );
}
