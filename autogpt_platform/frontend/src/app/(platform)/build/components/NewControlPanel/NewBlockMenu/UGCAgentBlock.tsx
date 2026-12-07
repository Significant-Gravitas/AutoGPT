import { RelativeTime } from "@/components/atoms/RelativeTime/RelativeTime";
import { Text } from "@/components/atoms/Text/Text";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { blockMenuButtonBase } from "./style";
import { cn } from "@/lib/utils";
import Image from "next/image";
import { isLocalStoreMediaUrl } from "@/lib/store-media";
import React, { ButtonHTMLAttributes } from "react";
import { highlightText } from "./helpers";
import { Loading03Icon, PlusSignIcon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { useImageFallback } from "@/hooks/useImageFallback";

interface Props extends ButtonHTMLAttributes<HTMLButtonElement> {
  isLoading?: boolean;
  title?: string;
  edited_time?: Date;
  version?: number;
  image_url: string | null;
  highlightedText?: string;
}

interface UGCAgentBlockComponent extends React.FC<Props> {
  Skeleton: React.FC<{ className?: string }>;
}

export const UGCAgentBlock: UGCAgentBlockComponent = ({
  isLoading,
  title,
  image_url,
  edited_time = new Date(),
  version,
  className,
  highlightedText,
  ...rest
}) => {
  const { showImage, handleImageError } = useImageFallback(image_url);

  return (
    <button
      type="button"
      className={cn(
        blockMenuButtonBase,
        "group flex h-[4.375rem] w-full min-w-[7.5rem] items-center justify-start gap-3 rounded-xl bg-surface-muted p-2.5 pr-3.5 text-start whitespace-normal",
        "hover:cursor-default hover:bg-surface-hover active:bg-surface-hover active:ring-1 active:ring-border-strong disabled:cursor-not-allowed",
        className,
      )}
      {...rest}
    >
      {showImage && image_url && (
        <div className="relative h-[3.125rem] w-[5.625rem] shrink-0 overflow-hidden rounded-md bg-surface">
          <Image
            src={image_url}
            unoptimized={isLocalStoreMediaUrl(image_url)}
            alt="integration-icon"
            fill
            sizes="5.625rem"
            className="w-full object-contain group-disabled:opacity-50"
            onError={handleImageError}
          />
        </div>
      )}
      <div className="flex min-w-0 flex-1 flex-col items-start gap-0.5">
        {title && (
          <Text
            variant="body"
            weight="medium"
            as="span"
            tone={rest.disabled ? "subtle" : "emphasis"}
            className="line-clamp-1"
          >
            {highlightText(title, highlightedText)}
          </Text>
        )}
        <div className="flex items-center space-x-1.5">
          {edited_time && (
            <Text
              variant="small"
              leading="5"
              as="span"
              tone={rest.disabled ? "subtle" : "muted"}
              className="line-clamp-1"
            >
              Edited <RelativeTime date={edited_time} variant="short" />
            </Text>
          )}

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
            tone={rest.disabled ? "subtle" : "muted"}
            className="line-clamp-1"
          >
            Version {version}
          </Text>

          <span className="rounded-xl bg-surface-active px-2">
            <Text
              variant="small"
              weight="medium"
              leading="5"
              as="span"
              tone="muted"
              className="block"
            >
              Your Workflow
            </Text>
          </span>
        </div>
      </div>
      <div
        className={cn(
          "flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-fill-bold group-disabled:bg-fill-subtle",
        )}
      >
        {isLoading ? (
          <Icon icon={Loading03Icon} spin tone="inverse" className="h-5 w-5" />
        ) : (
          <Icon
            icon={PlusSignIcon}
            tone="inverse"
            className="h-5 w-5"
            strokeWidth={2}
          />
        )}
      </div>
    </button>
  );
};

const UGCAgentBlockSkeleton: React.FC<{ className?: string }> = ({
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

UGCAgentBlock.Skeleton = UGCAgentBlockSkeleton;
