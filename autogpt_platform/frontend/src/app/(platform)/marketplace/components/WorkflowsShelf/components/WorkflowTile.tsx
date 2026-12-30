"use client";

import { formatMarketplaceCount } from "@/app/(platform)/marketplace/formatMarketplaceCount";
import { StoreAgent } from "@/app/api/__generated__/models/storeAgent";
import { isLocalStoreMediaUrl } from "@/lib/store-media";
import Image from "next/image";
import { useState } from "react";
import { ShelfTile } from "../../Shelf/ShelfTile";
import { pluralize } from "@/lib/pluralize";

interface Props {
  agent: StoreAgent;
}

export function WorkflowTile({ agent }: Props) {
  const [imageError, setImageError] = useState(false);
  const runs = agent.runs ?? 0;

  return (
    <ShelfTile
      testId="workflow-tile"
      href={`/marketplace/agent/${encodeURIComponent(agent.creator)}/${encodeURIComponent(agent.slug)}`}
      mediaClassName="bg-brand/10 ring-1 ring-foreground-base/5"
      media={
        agent.agent_image && !imageError ? (
          <Image
            src={agent.agent_image}
            unoptimized={isLocalStoreMediaUrl(agent.agent_image)}
            alt=""
            fill
            sizes="56px"
            className="object-cover"
            onError={() => setImageError(true)}
          />
        ) : null
      }
      title={agent.agent_name}
      subtitle={
        runs === 0
          ? "No runs"
          : `${formatMarketplaceCount(runs)} ${pluralize(runs, "run")}`
      }
    />
  );
}
