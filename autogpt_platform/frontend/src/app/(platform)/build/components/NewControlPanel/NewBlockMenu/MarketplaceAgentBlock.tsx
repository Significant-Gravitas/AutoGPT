import { Text } from "@/components/atoms/Text/Text";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/atoms/Tooltip/BaseTooltip";
import { blockMenuButtonBase } from "./style";
import { cn } from "@/lib/utils";
import { formatCount } from "@/lib/pluralize";
import Image from "next/image";
import React, { ButtonHTMLAttributes } from "react";
import Link from "next/link";
import { highlightText } from "./helpers";
import {
  LinkSquare01Icon,
  Loading03Icon,
  PlusSignIcon,
} from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { shouldBypassImageOptimization } from "@/lib/utils/image";
import { useImageFallback } from "@/hooks/useImageFallback";

interface Props extends ButtonHTMLAttributes<HTMLButtonElement> {
  title?: string;
  creator_name?: string;
  number_of_runs?: number;
  image_url?: string;
  highlightedText?: string;
  slug: string;
  loading: boolean;
  // Why it can't be added while the organization's plan has stopped. Its page
  // still opens, so the row takes the pointer and isn't `disabled`.
  offReason?: string | null;
}

interface MarketplaceAgentBlockComponent extends React.FC<Props> {
  Skeleton: React.FC<{ className?: string }>;
}

export const MarketplaceAgentBlock: MarketplaceAgentBlockComponent = ({
  title,
  image_url,
  creator_name,
  number_of_runs,
  className,
  loading,
  highlightedText,
  slug,
  offReason = null,
  onClick,
  ...rest
}) => {
  const { showImage, handleImageError } = useImageFallback(image_url);
  const isOff = Boolean(offReason);
  const isGrey = isOff || rest.disabled;

  const row = (
    <button
      type="button"
      aria-disabled={isOff || undefined}
      onClick={isOff ? undefined : onClick}
      className={cn(
        blockMenuButtonBase,
        "group flex h-[4.375rem] w-full min-w-[7.5rem] items-center justify-start gap-3 rounded-xl bg-surface-muted p-2.5 pr-3.5 text-start whitespace-normal",
        "hover:cursor-default hover:bg-surface-hover active:bg-surface-hover active:ring-1 active:ring-border-strong disabled:pointer-events-none",
        isOff && "hover:bg-surface-muted active:bg-surface-muted active:ring-0",
        className,
      )}
      {...rest}
    >
      <div className="relative h-[3.125rem] w-[5.625rem] overflow-hidden rounded-md bg-surface">
        {showImage && image_url && (
          <Image
            src={image_url}
            alt="integration-icon"
            fill
            sizes="5.625rem"
            unoptimized={shouldBypassImageOptimization(image_url)}
            className="w-full object-contain group-disabled:opacity-50 group-aria-disabled:opacity-50"
            onError={handleImageError}
          />
        )}
      </div>
      <div className="flex flex-1 flex-col items-start gap-0.5">
        {title && (
          <Text
            variant="body"
            weight="medium"
            as="span"
            tone={isGrey ? "subtle" : "emphasis"}
            className="line-clamp-1"
          >
            {highlightText(title, highlightedText)}
          </Text>
        )}
        <div className="flex items-center space-x-2.5">
          <Text
            variant="small"
            leading="5"
            as="span"
            tone={isGrey ? "subtle" : "muted"}
            className="truncate"
          >
            By {creator_name}
          </Text>

          <Text
            variant="body"
            weight="medium"
            leading="5"
            as="span"
            tone="subtle"
          >
            •
          </Text>

          <Text
            variant="small"
            leading="5"
            as="span"
            tone={isGrey ? "subtle" : "muted"}
            className="truncate"
          >
            {formatCount(number_of_runs ?? 0, "run")}
          </Text>
          <Text
            variant="body"
            weight="medium"
            leading="5"
            as="span"
            tone="subtle"
          >
            •
          </Text>
          <Link
            href={`/marketplace/agent/${creator_name}/${slug}`}
            className="flex gap-0.5 truncate"
            onClick={(e) => e.stopPropagation()}
          >
            <Text
              variant="small"
              weight="medium"
              leading="5"
              decoration="underline"
              as="span"
              tone="info-strong"
            >
              Workflow page
            </Text>
            <Icon
              icon={LinkSquare01Icon}
              tone="info-strong"
              className="h-4 w-4"
              strokeWidth={1}
            />
          </Link>
        </div>
      </div>
      <div
        className={cn(
          "flex h-7 min-w-7 items-center justify-center rounded-lg bg-fill-bold group-disabled:bg-fill-subtle group-aria-disabled:bg-fill-subtle",
        )}
      >
        {!loading ? (
          <Icon
            icon={PlusSignIcon}
            tone="inverse"
            className="h-5 w-5"
            strokeWidth={2}
          />
        ) : (
          <Icon icon={Loading03Icon} spin className="h-5 w-5" />
        )}
      </div>
    </button>
  );

  if (!isOff) return row;
  return (
    <Tooltip>
      <TooltipTrigger asChild>{row}</TooltipTrigger>
      <TooltipContent>{offReason}</TooltipContent>
    </Tooltip>
  );
};

const MarketplaceAgentBlockSkeleton: React.FC<{ className?: string }> = ({
  className,
}) => {
  return (
    <Skeleton
      className={cn(
        "flex h-[4.375rem] w-full min-w-[7.5rem] items-center justify-start rounded-xl",
        className,
      )}
    >
      <div className="flex w-full items-center justify-start gap-3 p-2.5 pr-3.5">
        <Skeleton
          variant="nested"
          className="h-[3.125rem] w-[5.625rem] rounded-md"
        />
        <div className="flex flex-1 flex-col items-start gap-0.5">
          <Skeleton variant="nested" className="h-[1.375rem] w-24 rounded" />
          <div className="flex items-center gap-1">
            <Skeleton variant="nested" className="h-5 w-16 rounded" />

            <Skeleton variant="nested" className="h-5 w-16 rounded" />
          </div>
        </div>
        <Skeleton variant="nested" className="h-7 w-7 rounded-lg" />
      </div>
    </Skeleton>
  );
};

MarketplaceAgentBlock.Skeleton = MarketplaceAgentBlockSkeleton;
