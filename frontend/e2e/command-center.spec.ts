import { expect, test, type Page } from "@playwright/test";

/**
 * The paths a clinician and an operator actually take, in a browser:
 * sign-in (with and without MFA), the cell gallery and its keyboard, marked
 * cells landing in the decision form, the Kazakh interface, role limits and
 * the operations panel.
 */

async function signIn(page: Page, role: RegExp): Promise<void> {
  await page.goto("/login");
  await page.getByRole("button", { name: role }).click();
  await page.getByRole("button", { name: "Продолжить" }).click();
  // Roles that need a second factor enrol on first sign-in; the demo shows
  // the current one-time code on screen, the way an authenticator would.
  // Wait for whichever comes first: the workspace or the enrolment screen.
  await page.waitForFunction(
    () => location.pathname.startsWith("/app") || document.body.innerText.includes("Я сохранил коды восстановления"),
    null,
    { timeout: 90_000 },
  );
  const saved = page.getByRole("checkbox", { name: "Я сохранил коды восстановления в надёжном месте" });
  if (await saved.isVisible()) {
    await saved.check();
    const body = await page.locator("body").innerText();
    const code = body.match(/ТЕКУЩИЙ КОД\s+(\d{6})/i)?.[1];
    expect(code, "demo shows the current one-time code").toBeTruthy();
    await page.getByPlaceholder("000000").fill(code!);
    await page.getByRole("button", { name: "Активировать и войти" }).click();
  }
  await expect(page).toHaveURL(/\/app/);
}

test("a lab technician signs in without a second factor and sees the shift overview", async ({ page }) => {
  await signIn(page, /^Лаборант/);
  await expect(page.getByText("Обзор смены").first()).toBeVisible();
});

test("the cell gallery: keyboard marking sends cells to the decision form", async ({ page }) => {
  await signIn(page, /^Врач-гематолог/);
  await page.goto("/app/cases/CASE-2026-000001?tab=gallery");
  const tiles = page.locator('[id^="tile-"]');
  await expect(tiles.first()).toBeVisible();
  expect(await tiles.count()).toBeGreaterThan(5);

  // Arrows move over the tiles, Space marks, Esc clears.
  await page.keyboard.press("ArrowRight");
  await page.keyboard.press("Space");
  await expect(page.getByText("Отмечено: 1")).toBeVisible();
  await page.keyboard.press("ArrowRight");
  await page.keyboard.press("Space");
  await expect(page.getByText("Отмечено: 2")).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(page.getByText("Отмечено: 0")).toBeVisible();

  // Back to the first tile — the most suspicious cell — and send it alone.
  await page.keyboard.press("ArrowLeft");
  await page.keyboard.press("ArrowLeft");
  await page.keyboard.press("Space");
  await expect(page.getByText("Отмечено: 1")).toBeVisible();
  const first = (await tiles.first().getAttribute("id"))!.replace(/^tile-/, "");
  await page.getByRole("button", { name: "В исправления" }).click();
  // The decision form now holds one correction for exactly that cell,
  // pre-set to the model that flagged it.
  const cell = page.locator("select").filter({ has: page.locator(`option[value="${first}"]`) });
  await expect(cell).toHaveCount(1);
  await expect(cell).toHaveValue(first);
  await expect(page.locator("select").filter({ has: page.locator('option[value="wbc_leukemia"]') }).first())
    .not.toHaveValue("");
});

test("only flagged cells: the F key filters the gallery", async ({ page }) => {
  await signIn(page, /^Врач-гематолог/);
  await page.goto("/app/cases/CASE-2026-000001?tab=gallery");
  const tiles = page.locator('[id^="tile-"]');
  await expect(tiles.first()).toBeVisible();
  const all = await tiles.count();
  await page.keyboard.press("f");
  await expect.poll(async () => tiles.count()).toBeLessThan(all);
});

test("a lab technician sees the gallery but cannot send corrections", async ({ page }) => {
  await signIn(page, /^Лаборант/);
  await page.goto("/app/cases/CASE-2026-000001?tab=gallery");
  await expect(page.locator('[id^="tile-"]').first()).toBeVisible();
  await expect(page.getByRole("button", { name: "В исправления" })).toHaveCount(0);
});

test("the Kazakh interface translates the gallery", async ({ page }) => {
  await signIn(page, /^Врач-гематолог/);
  await page.goto("/app/cases/CASE-2026-000001?tab=gallery");
  await page.getByRole("button", { name: /^Қаз/ }).first().click();
  await expect(page.getByText("Жасушалар галереясы").first()).toBeVisible();
  await expect(page.getByText("Тек белгіленгендер").first()).toBeVisible();
});

test("an ML engineer sees the operations panel on the overview", async ({ page }) => {
  await signIn(page, /^ML-инженер/);
  await expect(page.getByRole("heading", { name: "Система" })).toBeVisible();
  await expect(page.getByText("Готово анализов")).toBeVisible();
  await expect(page.getByText("Свободно на диске")).toBeVisible();
});

test("model cards list the released versions", async ({ page }) => {
  await page.goto("/models");
  await expect(page.getByText("2.1.0").first()).toBeVisible();
});

test("the HemoAtlas passport shows its gate and what it does not do", async ({ page }) => {
  await page.goto("/models");
  await expect(page.getByRole("heading", { name: "HemoAtlas — атлас эталонных клеток" })).toBeVisible();
  await expect(page.getByText("PBC: атлас не согласен с ошибками пары №5 + №13")).toBeVisible();
  await expect(page.getByText("основа: DinoBloom-S (Koch et al., MICCAI 2024), веса без изменений", { exact: false })).toBeVisible();
});
