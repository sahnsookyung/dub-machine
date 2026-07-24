import AxeBuilder from "@axe-core/playwright";
import { expect, test } from "@playwright/test";

test("workstation project workflow is keyboard reachable and accessible", async ({
  page,
}) => {
  await page.goto("/");
  await expect(page.getByText("DUB MACHINE", { exact: true })).toBeVisible();
  await page.keyboard.press("Tab");
  await expect(page.locator(":focus")).not.toHaveCount(0);

  const projectName = `E2E ${Date.now()}`;
  await page.getByRole("button", { name: "＋ NEW PROJECT" }).click();
  await page.getByRole("textbox", { name: "Project name" }).fill(projectName);
  await page.getByRole("button", { name: "CREATE" }).click();
  await expect(page.getByRole("heading", { name: projectName })).toBeVisible();

  await page
    .getByRole("button", { name: "TERMINOLOGY · MEMORY · ASSISTED PREVIEWS" })
    .click();
  await page.getByRole("textbox", { name: "Source term" }).fill("서울");
  await page.getByRole("textbox", { name: "Required target form" }).fill("Seoul");
  await page.getByRole("button", { name: "ADD TERM" }).click();
  await expect(page.getByText("서울→Seoul", { exact: true })).toBeVisible();

  const results = await new AxeBuilder({ page }).analyze();
  expect(
    results.violations.filter((violation) =>
      ["serious", "critical"].includes(violation.impact ?? ""),
    ),
  ).toEqual([]);
});
