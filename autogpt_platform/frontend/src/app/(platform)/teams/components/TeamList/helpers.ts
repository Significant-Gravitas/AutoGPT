// The rows' columns on a wide screen, with or without the team admins.
const WITH_ADMINS =
  "md:grid-cols-[minmax(0,2fr)_6rem_6rem_6rem_minmax(0,2fr)_7rem_6rem]";
const WITHOUT_ADMINS = "md:grid-cols-[minmax(0,3fr)_6rem_6rem_6rem_7rem_6rem]";

export function teamColumns(showAdmins: boolean) {
  return showAdmins ? WITH_ADMINS : WITHOUT_ADMINS;
}
