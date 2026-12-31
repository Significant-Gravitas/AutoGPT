export enum IconType {
  Marketplace,
  Library,
  Builder,
  Edit,
  LayoutDashboard,
  UploadCloud,
  Settings,
  LogOut,
  AutoGPTLogo,
  Sliders,
  Chat,
  Billing,
  Help,
  WhatsNew,
}

export type MenuItemGroup = {
  groupName?: string;
  items: {
    icon: IconType;
    text: string;
    href?: string;
    external?: boolean;
    onClick?: () => void;
  }[];
};

// Inside an organization its card leads to its settings and billing, so the
// person's rows are one, and it says whose settings they are.
const YOUR_SETTINGS: MenuItemGroup["items"] = [
  {
    icon: IconType.Settings,
    text: "Your settings",
    href: "/settings/profile",
  },
];

export function getAccountMenuItems(
  userRole?: string,
  isBillingEnabled = true,
  isInOrganization = false,
): MenuItemGroup[] {
  const footerItems: MenuItemGroup["items"] = [
    {
      icon: IconType.WhatsNew,
      text: "What's new",
      href: "https://agpt.co/docs/platform/changelog/changelog/",
      external: true,
    },
    {
      icon: IconType.Help,
      text: "Help & Docs",
      href: "https://agpt.co/docs",
      external: true,
    },
  ];

  if (userRole === "admin") {
    footerItems.push({
      icon: IconType.Sliders,
      text: "Admin",
      href: "/admin/users",
    });
  }

  footerItems.push({
    icon: IconType.LogOut,
    text: "Log out",
  });

  return [
    {
      items: isInOrganization
        ? YOUR_SETTINGS
        : [
            {
              icon: IconType.Edit,
              text: "Profile",
              href: "/settings/profile",
            },
            {
              icon: IconType.Settings,
              text: "Settings",
              href: "/settings/account",
            },
            ...(isBillingEnabled
              ? [
                  {
                    icon: IconType.Billing,
                    text: "Billing",
                    href: "/settings/billing",
                  },
                ]
              : []),
          ],
    },
    {
      items: footerItems,
    },
  ];
}
