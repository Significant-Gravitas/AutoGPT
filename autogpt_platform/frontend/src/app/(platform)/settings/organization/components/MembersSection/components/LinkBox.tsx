"use client";

import { Copy01Icon, Link01Icon } from "@hugeicons/core-free-icons";

import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";

import { copyLink } from "../invitationLink";

interface Props {
  link: string;
}

export function LinkBox({ link }: Props) {
  return (
    <div className="flex items-center gap-2 rounded-xl border border-border-base p-2 pl-3">
      <Icon icon={Link01Icon} size={14} tone="muted" className="shrink-0" />
      {/* ph-no-capture keeps the link out of session replays. */}
      <div className="ph-no-capture min-w-0 flex-1">
        <Text
          as="code"
          variant="small"
          tone="emphasis"
          mono
          className="block truncate select-all"
        >
          {link}
        </Text>
      </div>
      <Button
        variant="secondary"
        size="small"
        leadingIcon={Copy01Icon}
        onClick={() => copyLink(link)}
      >
        Copy
      </Button>
    </div>
  );
}
