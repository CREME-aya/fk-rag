// Theme follows the OS, like the portal. Period chips fill the date fields.
const dark = window.matchMedia("(prefers-color-scheme: dark)");
const applyTheme = () => document.documentElement.dataset.theme = dark.matches ? "dark" : "light";
applyTheme();
dark.addEventListener("change", applyTheme);
document.querySelectorAll("[data-period]").forEach(chip => chip.addEventListener("click", () => {
  const form = chip.closest("form");
  form.querySelector("[name=period]").value = chip.dataset.period;
  form.submit();
}));
