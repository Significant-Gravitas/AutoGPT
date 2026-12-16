import { Button } from "@/components/atoms/Button/Button";
import { scrollbarStyles } from "@/components/styles/scrollbars";
import { isComposingEvent } from "@/lib/keyboard";
import { cn } from "@/lib/utils";
import * as RXDialog from "@radix-ui/react-dialog";
import {
  CSSProperties,
  PropsWithChildren,
  useCallback,
  useEffect,
  useRef,
  useState,
} from "react";
import { DialogCtx, DialogVariant } from "../useDialogCtx";
import { useHeightTransition } from "../useHeightTransition";
import { compactStyles, modalStyles } from "./styles";
import { Cancel01Icon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";

type BaseProps = DialogCtx & PropsWithChildren;

interface Props extends BaseProps {
  title: React.ReactNode;
  variant: DialogVariant;
  styling: CSSProperties | undefined;
  withGradient?: boolean;
}

/**
 * Check if an external picker (like Google Drive) is currently open.
 * Used to prevent dialog from closing when user interacts with the picker.
 */
function isExternalPickerOpen(): boolean {
  return document.body.hasAttribute("data-google-picker-open");
}

export function DialogWrap({
  children,
  title,
  variant,
  styling = {},
  className,
  isForceOpen,
  handleClose,
  handleCloseAutoFocus,
}: Props) {
  const [popup, setPopup] = useState<HTMLDivElement | null>(null);
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const [hasVerticalScrollbar, setHasVerticalScrollbar] = useState(false);
  const isCompact = variant === "compact";

  // Prevent dialog from closing when external picker is open or when forceOpen is true
  const handleInteractOutside = useCallback(
    (event: Event) => {
      if (isExternalPickerOpen() || isForceOpen) {
        event.preventDefault();
        return;
      }
      handleClose();
    },
    [handleClose, isForceOpen],
  );

  const handlePointerDownOutside = useCallback(
    (event: Event) => {
      if (isExternalPickerOpen() || isForceOpen) {
        event.preventDefault();
      }
    },
    [isForceOpen],
  );

  const handleFocusOutside = useCallback(
    (event: Event) => {
      if (isExternalPickerOpen() || isForceOpen) {
        event.preventDefault();
      }
    },
    [isForceOpen],
  );

  // Radix closes the dialog on Escape by default, through onOpenChange. Veto it
  // while an IME is composing, so Escape dismisses the candidate window without
  // losing the dialog, and when the dialog is force-open — matching the sibling
  // handlers above and skipping a dismiss path that Dialog.tsx would undo.
  function handleEscapeKeyDown(event: KeyboardEvent) {
    if (isForceOpen || isComposingEvent(event)) event.preventDefault();
  }

  useHeightTransition(popup);

  useEffect(() => {
    function update() {
      const el = scrollRef.current;
      // Held short of its content while it eases to a new height, the viewport
      // overflows without needing a scrollbar.
      if (!el || el.closest("[data-resizing]")) return;
      setHasVerticalScrollbar(el.scrollHeight > el.clientHeight + 1);
    }
    update();
    const ro = new ResizeObserver(update);
    if (scrollRef.current) ro.observe(scrollRef.current);
    window.addEventListener("resize", update);
    return () => {
      ro.disconnect();
      window.removeEventListener("resize", update);
    };
  }, []);

  return (
    <RXDialog.Portal>
      <RXDialog.Overlay
        data-dialog-overlay
        data-slot="dialog-overlay"
        className={modalStyles.overlay}
      />
      <RXDialog.Content
        ref={setPopup}
        data-dialog-content
        onInteractOutside={handleInteractOutside}
        onPointerDownOutside={handlePointerDownOutside}
        onFocusOutside={handleFocusOutside}
        onEscapeKeyDown={handleEscapeKeyDown}
        onCloseAutoFocus={handleCloseAutoFocus}
        data-slot="dialog-popup"
        className={cn(
          "group/dialog",
          modalStyles.content,
          isCompact && compactStyles.content,
          className,
        )}
        // oxlint-disable-next-line design-system/no-inline-styles -- the public `styling` prop, passed through from callers
        style={styling}
      >
        <div
          data-slot="dialog-header"
          className={cn(
            "flex items-center justify-between px-2",
            title ? (isCompact ? compactStyles.header : "pb-6") : "pb-0",
          )}
        >
          {title ? (
            <RXDialog.Title
              data-slot="dialog-title"
              className={isCompact ? compactStyles.title : modalStyles.title}
            >
              {title}
            </RXDialog.Title>
          ) : (
            <RXDialog.Title data-slot="dialog-title" className="sr-only">
              Dialog
            </RXDialog.Title>
          )}

          {isForceOpen ? null : (
            <Button
              variant="icon"
              size={isCompact ? "icon-sm" : "icon"}
              shape={isCompact ? "soft" : undefined}
              onClick={handleClose}
              aria-label="Close"
              data-slot="dialog-close"
              className={cn(
                "absolute top-4 right-4 z-overlay",
                isCompact ? "top-3 right-3" : "size-[2.5rem]",
              )}
              withTooltip={false}
            >
              <Icon
                data-slot="dialog-close-icon"
                icon={Cancel01Icon}
                width="1rem"
              />
            </Button>
          )}
        </div>
        <RXDialog.Description
          data-slot="dialog-description"
          className="sr-only"
        >
          Dialog
        </RXDialog.Description>
        <div data-slot="dialog-body" className="flex min-h-0 flex-1 flex-col">
          <div
            ref={scrollRef}
            data-slot="dialog-viewport"
            className={cn(
              "flex-1 overflow-x-hidden overflow-y-auto px-2 group-data-[resizing]/dialog:overflow-y-hidden",
              scrollbarStyles,
              hasVerticalScrollbar
                ? "-mr-6 [scrollbar-gutter:stable]"
                : "mr-0 [scrollbar-gutter:auto]",
            )}
          >
            {children}
          </div>
        </div>
      </RXDialog.Content>
    </RXDialog.Portal>
  );
}
