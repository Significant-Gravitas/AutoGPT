import { cn } from "@/lib/utils";
import { useReactFlow } from "@xyflow/react";
import { Button } from "@/components/atoms/Button/Button";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/atoms/Tooltip/BaseTooltip";
import { memo, useEffect, useState } from "react";
import { useSearchParams, useRouter } from "next/navigation";
import { useTutorialStore } from "@/app/(platform)/build/stores/tutorialStore";
import { startTutorial, setTutorialLoadingCallback } from "../../tutorial";
import {
  FullScreenIcon,
  Loading03Icon,
  MinusSignIcon,
  PlusSignIcon,
  Presentation01Icon,
  SquareLock02Icon,
  SquareUnlock02Icon,
} from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { useBuilderTenantScope } from "@/app/(platform)/build/hooks/useBuilderTenantScope";
import { getBuilderHref } from "@/services/org-team/builder";

export const CustomControls = memo(
  ({
    setIsLocked,
    isLocked,
    isReadOnly = false,
  }: {
    isLocked: boolean;
    setIsLocked: (isLocked: boolean) => void;
    isReadOnly?: boolean;
  }) => {
    const { zoomIn, zoomOut, fitView } = useReactFlow();
    const { isTutorialRunning, setIsTutorialRunning } = useTutorialStore();
    const [isTutorialLoading, setIsTutorialLoading] = useState(false);
    const searchParams = useSearchParams();
    const router = useRouter();
    const tenantScope = useBuilderTenantScope();

    useEffect(() => {
      setTutorialLoadingCallback(setIsTutorialLoading);
      return () => setTutorialLoadingCallback(() => {});
    }, []);

    const handleTutorialClick = () => {
      if (isTutorialLoading) return;

      const flowId = searchParams.get("flowID");
      if (flowId) {
        router.push(
          getBuilderHref({
            view: "new",
            organizationId: tenantScope.organizationId,
            teamId: tenantScope.teamId,
          }),
        );
        return;
      }

      startTutorial();
      setIsTutorialRunning(true);
    };

    const controls = [
      {
        id: "zoom-in-button",
        icon: <Icon aria-hidden icon={PlusSignIcon} className="size-3.5" />,
        label: "Zoom In",
        onClick: () => zoomIn(),
        className: "h-10 w-10 border-none",
      },
      {
        id: "zoom-out-button",
        icon: <Icon aria-hidden icon={MinusSignIcon} className="size-3.5" />,
        label: "Zoom Out",
        onClick: () => zoomOut(),
        className: "h-10 w-10 border-none",
      },
      {
        id: "tutorial-button",
        icon: isTutorialLoading ? (
          <Icon aria-hidden icon={Loading03Icon} spin className="size-3.5" />
        ) : (
          <Icon aria-hidden icon={Presentation01Icon} className="size-3.5" />
        ),
        label: isTutorialLoading ? "Loading Tutorial..." : "Start Tutorial",
        onClick: handleTutorialClick,
        className: `h-10 w-10 border-none ${isTutorialRunning || isTutorialLoading ? "bg-surface-hover" : "bg-surface"}`,
        disabled: isTutorialLoading,
      },
      {
        id: "fit-view-button",
        icon: <Icon aria-hidden icon={FullScreenIcon} className="size-3.5" />,
        label: "Fit View",
        onClick: () => fitView({ padding: 0.2, duration: 800, maxZoom: 1 }),
        className: "h-10 w-10 border-none",
      },
      {
        id: "lock-button",
        icon: !isLocked ? (
          <Icon aria-hidden icon={SquareUnlock02Icon} className="size-3.5" />
        ) : (
          <Icon aria-hidden icon={SquareLock02Icon} className="size-3.5" />
        ),
        label: isReadOnly
          ? "Canvas is locked because this is a read-only workflow"
          : "Toggle Lock",
        onClick: () => setIsLocked(!isLocked),
        className: `h-10 w-10 border-none ${isLocked ? "bg-surface-hover" : "bg-surface"}`,
        disabled: isReadOnly,
      },
    ];

    return (
      <div
        data-id="custom-controls"
        className="absolute bottom-4 left-4 z-raised flex flex-col items-center gap-2 rounded-pill bg-surface px-1 py-2 shadow-lg"
      >
        {controls.map((control) => (
          <Tooltip key={control.id} delayDuration={0}>
            <TooltipTrigger asChild>
              <Button
                variant="icon"
                size={"small"}
                onClick={control.onClick}
                className={control.className}
                data-id={control.id}
                disabled={control.disabled}
              >
                <span
                  className={cn(
                    "flex",
                    !control.disabled && "text-foreground-secondary",
                  )}
                >
                  {control.icon}
                </span>
                <span className="sr-only">{control.label}</span>
              </Button>
            </TooltipTrigger>
            <TooltipContent side="right">{control.label}</TooltipContent>
          </Tooltip>
        ))}
      </div>
    );
  },
);

CustomControls.displayName = "CustomControls";
