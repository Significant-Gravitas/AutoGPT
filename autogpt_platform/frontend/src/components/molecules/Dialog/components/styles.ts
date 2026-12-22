// Common styles as Tailwind class strings
const commonStyles = {
  title: "font-poppins md:text-lead leading-none",
  overlay:
    "fixed inset-0 z-overlay bg-overlay/20 backdrop-blur-md animate-fade-in",
  content:
    "bg-surface p-6 fixed rounded-2xlarge flex flex-col z-overlay w-full",
};

// Modal specific styles
export const modalStyles = {
  ...commonStyles,
  content: `${commonStyles.content} p-6 min-w-[40vw] max-w-[60vw] max-h-[95vh] top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2`,
  iconWrap:
    "absolute top-2 right-3 bg-transparent p-2 rounded-pill transition-colors duration-300 ease-in-out outline-none border-none",
  icon: "w-4 h-4 text-foreground-emphasis",
};

// The modal's width steps, as the max-width each replaces max-w-[60vw] with.
// min-w-[40vw] still applies, and the drawer below lg is always full width.
export const modalSizes = {
  sm: "max-w-md",
  md: "max-w-[30rem]",
  lg: "max-w-lg",
  xl: "max-w-[37.5rem]",
  "2xl": "max-w-[40rem]",
} as const;

export const modalSizeRem = {
  sm: 28,
  md: 30,
  lg: 32,
  xl: 37.5,
  "2xl": 40,
} satisfies Record<keyof typeof modalSizes, number>;

// Compact variant: dense neutral dialog for in-app forms — smaller radius,
// tighter padding, sans title.
export const compactStyles = {
  content: "rounded-xl p-5",
  title: "font-sans text-body-lg font-medium leading-6 text-foreground-strong",
  header: "pb-4",
  // Bottom sheet keeps its top-only radius; only the padding tightens.
  drawerContent: "p-5",
};

// Drawer specific styles
export const drawerStyles = {
  ...commonStyles,
  content: `${commonStyles.content} max-h-[90vh] w-full bottom-0 rounded-br-none rounded-bl-none min-h-0`,
};
