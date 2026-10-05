import fs from "node:fs/promises";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { Presentation, PresentationFile } from "@oai/artifact-tool";

const workspaceDir = process.cwd();
const skillDir = "C:/Users/arman/.codex/plugins/cache/openai-primary-runtime/presentations/26.909.12148/skills/presentations";
const buildDir = path.join(workspaceDir, "tmp", "video_deck_build");
const finalPath = path.join(workspaceDir, "output", "presentations", "HemoScan_Edge_Видео_фон_Кузаиров_Арман_2026_v2.pptx");
await fs.mkdir(buildDir, { recursive: true });
await fs.mkdir(path.dirname(finalPath), { recursive: true });

const { applyPresentationChartFont, finalizePresentation } = await import(
  pathToFileURL(path.join(skillDir, "container_tools/artifact_tool_utils.mjs")).href,
);

const W = 1280;
const H = 720;
const presentation = Presentation.create({ slideSize: { width: W, height: H } });
presentation.theme.colorScheme = {
  name: "HemoScan Edge Video",
  themeColors: {
    bg1: "#111111", bg2: "#1D1D1D", tx1: "#F2F0ED", tx2: "#B8B4B0",
    accent1: "#FF4A45", accent2: "#F4C73A", accent3: "#2CCB63",
    accent4: "#77736F", accent5: "#8E8A86", accent6: "#FFFFFF",
    hlink: "#55D6FF", folHlink: "#FF4A45",
  },
};

const C = {
  bg: "#111111", surface: "#1D1D1D", surface2: "#242424", white: "#F2F0ED",
  muted: "#B8B4B0", dim: "#77736F", red: "#FF4A45", yellow: "#F4C73A",
  green: "#2CCB63", line: "#3A3A3A",
};
const titleFont = "Georgia";
const bodyFont = "Calibri";

const asset = (...parts) => path.join(workspaceDir, ...parts);
const img = {
  cover: asset("tmp", "video_deck_source_unpacked", "ppt", "media", "image.png"),
  smear: asset("tmp", "video_deck_source_unpacked", "ppt", "media", "image2.jpeg"),
  cellMap: asset("presentation", "assets", "ui", "case_cell_map.png"),
  critical: asset("presentation", "assets", "critical_examples", "critical_annotated_smear.jpg"),
  crop: asset("presentation", "assets", "critical_examples", "blast_cell_014_WBC_BlastLike_0.68_ALERT_LEUKEMIA.png"),
};

const bytes = {};
for (const [key, file] of Object.entries(img)) bytes[key] = await fs.readFile(file);

function addText(slide, text, left, top, width, height, style = {}) {
  const shape = slide.shapes.add({
    geometry: "textbox",
    name: style.name,
    position: { left, top, width, height },
    fill: "none",
    line: { fill: "none", width: 0 },
  });
  shape.text = text;
  shape.text.style = {
    typeface: style.typeface ?? bodyFont,
    fontSize: style.fontSize ?? 24,
    color: style.color ?? C.white,
    bold: style.bold ?? false,
    italic: style.italic ?? false,
    alignment: style.alignment ?? "left",
    autoFit: "none",
  };
  return shape;
}

function addBox(slide, left, top, width, height, fill = C.surface, lineFill = C.line, radius = 16) {
  return slide.shapes.add({
    geometry: "roundRect",
    position: { left, top, width, height },
    fill,
    line: { style: "solid", fill: lineFill, width: 1 },
    borderRadius: radius,
  });
}

function addImage(slide, blob, contentType, left, top, width, height, opts = {}) {
  return slide.images.add({
    blob,
    contentType,
    alt: opts.alt ?? "HemoScan visual",
    fit: opts.fit ?? "cover",
    position: { left, top, width, height },
    crop: opts.crop,
    geometry: opts.geometry ?? "roundRect",
    borderRadius: opts.borderRadius ?? 18,
  });
}

function baseSlide(kicker, title, page, subtitle = "") {
  const slide = presentation.slides.add();
  slide.background.fill = C.bg;
  addText(slide, kicker.toUpperCase(), 500, 34, 680, 22, { fontSize: 15, color: C.dim, bold: true });
  addText(slide, title, 500, 68, 730, 112, { fontSize: 46, typeface: titleFont, color: C.white });
  if (subtitle) addText(slide, subtitle, 500, 178, 720, 54, { fontSize: 23, color: C.muted });
  addText(slide, String(page).padStart(2, "0"), 1192, 674, 40, 22, { fontSize: 15, color: C.dim, bold: true, alignment: "right" });
  return slide;
}

function addNote(slide, text) {
  slide.speakerNotes.textFrame.setText(text);
  slide.speakerNotes.setVisible(true);
}

// 1. Cover
{
  const slide = presentation.slides.add();
  slide.background.fill = C.bg;
  addImage(slide, bytes.cover, "image/png", 430, 0, 850, 720, { alt: "Красное микроскопическое кольцо клеток", geometry: "rect", borderRadius: 0, fit: "cover" });
  slide.shapes.add({ geometry: "rect", position: { left: 430, top: 0, width: 850, height: 720 }, fill: "#111111B8", line: { fill: "none", width: 0 } });
  addText(slide, "НАУЧНО-ИНЖЕНЕРНЫЙ ПРОЕКТ", 500, 116, 660, 24, { fontSize: 16, color: C.red, bold: true });
  addText(slide, "HemoScan\nEdge", 500, 160, 680, 170, { fontSize: 70, typeface: titleFont, color: C.white });
  addText(slide, "Проверяемая система анализа\nизображений мазков крови", 505, 360, 620, 90, { fontSize: 29, color: C.muted });
  addText(slide, "Кузаиров Арман\nКокшетау · 2026", 505, 545, 400, 70, { fontSize: 23, color: C.white, bold: true });
  addText(slide, "01 / 06", 1150, 674, 82, 22, { fontSize: 15, color: C.dim, bold: true, alignment: "right" });
  addNote(slide, "0:00–0:14. Назвать имя, город и одним предложением объяснить HemoScan Edge.");
}

// 2. Problem
{
  const slide = baseSlide("Проблема", "Сотни клеток в одном кадре", 2, "Одна высокая метрика модели ещё не делает процесс надёжным.");
  addText(slide, "93", 500, 238, 170, 74, { fontSize: 68, typeface: titleFont, color: C.red, bold: true });
  addText(slide, "объекта на одном поле", 650, 262, 370, 38, { fontSize: 23, color: C.white, bold: true });
  addImage(slide, bytes.smear, "image/jpeg", 500, 312, 730, 286, { alt: "Размеченный снимок мазка крови", geometry: "roundRect", borderRadius: 20, fit: "cover" });
  addBox(slide, 500, 614, 730, 48, C.surface, C.red, 12);
  addText(slide, "Фокус, освещение и окраска меняют входные данные.", 520, 626, 690, 28, { fontSize: 20, color: C.white, bold: true });
  addNote(slide, "0:14–0:34. Объяснить, почему один классификатор может уверенно ошибиться.");
}

// 3. Working software core
{
  const slide = baseSlide("Программное ядро", "От изображения к проверяемому кейсу", 3, "Каждый вывод связан с кадром, версиями моделей и аудитом.");
  addImage(slide, bytes.cellMap, "image/png", 500, 250, 730, 320, { alt: "Карта клеток HemoScan", geometry: "roundRect", borderRadius: 18, fit: "cover" });
  addBox(slide, 500, 572, 730, 75, C.surface, C.green, 14);
  addText(slide, "Twin Brain сохраняет расхождения", 525, 582, 520, 28, { fontSize: 23, color: C.green, bold: true });
  addText(slide, "Case Bundle связывает результат с исходным кадром", 525, 615, 660, 24, { fontSize: 18, color: C.muted });
  addText(slide, "1  Детекция клеток", 500, 212, 225, 30, { fontSize: 20, color: C.white, bold: true });
  addText(slide, "2  PyTorch + Keras", 755, 212, 220, 30, { fontSize: 20, color: C.white, bold: true });
  addText(slide, "3  Ручная проверка", 1000, 212, 220, 30, { fontSize: 20, color: C.white, bold: true });
  addNote(slide, "0:34–0:58. Показать работающую веб-платформу, Twin Brain и Case Bundle.");
}

// 4. Results with editable native chart
{
  const slide = baseSlide("Результаты", "Отложенная тестовая выборка", 4, "Внутренняя инженерная оценка, не клиническая валидация.");
  addText(slide, "4 898", 500, 260, 285, 90, { fontSize: 70, typeface: titleFont, color: C.white, bold: true });
  addText(slide, "лейкоцитов в WBC-тесте", 505, 345, 300, 36, { fontSize: 22, color: C.muted });
  addText(slide, "91,14%", 500, 430, 280, 82, { fontSize: 62, typeface: titleFont, color: C.yellow, bold: true });
  addText(slide, "mAP50 детектора", 505, 500, 280, 34, { fontSize: 22, color: C.muted });
  const chart = slide.charts.add("bar", {
    position: { left: 800, top: 250, width: 430, height: 320 },
    title: "macro-F1, %",
    titlePlacement: "aboveChart",
    titleTextStyle: { typeface: bodyFont, fontSize: 19, fill: C.white, bold: true },
    categories: ["WBC formula", "Anemia-like"],
    series: [
      { name: "PyTorch", values: [97.62, 84.455], fill: C.white },
      { name: "Keras", values: [92.03, 67.78], fill: C.dim },
    ],
    barOptions: { direction: "bar", grouping: "clustered", gapWidth: 58 },
    hasLegend: true,
    legend: { position: "bottom", textStyle: { typeface: bodyFont, fontSize: 15, fill: C.muted } },
    xAxis: { visible: false, min: 0, max: 100, majorGridlines: null },
    yAxis: { textStyle: { typeface: bodyFont, fontSize: 16, fill: C.muted }, line: { style: "solid", fill: C.line, width: 1 } },
    dataLabels: { showValue: true, position: "outEnd", textStyle: { typeface: bodyFont, fontSize: 16, fill: C.white, bold: true } },
    chartFill: C.surface,
    chartLine: { style: "solid", fill: C.line, width: 1 },
    plotAreaFill: C.surface,
    plotAreaLine: { style: "solid", fill: C.surface, width: 0 },
  });
  applyPresentationChartFont(chart, { fontFamily: bodyFont });
  addNote(slide, "0:58–1:23. Назвать 4 898 клеток, macro-F1 97,62% против 92,03%, mAP50 91,14%. Не называть это клинической точностью всей системы.");
}

// 5. Hardware next stage
{
  const slide = baseSlide("Следующий этап", "Аппаратный контур HemoScan Edge", 5, "Архитектура спроектирована; сборка и экспериментальная проверка впереди.");
  const pc = addBox(slide, 500, 260, 215, 220, C.surface, C.line, 18);
  const pi = addBox(slide, 755, 260, 215, 220, C.surface, C.yellow, 18);
  const robot = addBox(slide, 1010, 260, 220, 220, C.surface, C.red, 18);
  addText(slide, "ОСНОВНОЙ ПК", 520, 285, 175, 30, { fontSize: 20, color: C.white, bold: true, alignment: "center" });
  addText(slide, "тяжёлый inference\nDocker · API\nCase Bundle", 520, 335, 175, 100, { fontSize: 22, color: C.muted, alignment: "center" });
  addText(slide, "CYBERDECK", 775, 285, 175, 30, { fontSize: 20, color: C.yellow, bold: true, alignment: "center" });
  addText(slide, "Raspberry Pi 5\nкамера · автофокус\nочередь кадров", 775, 335, 175, 100, { fontSize: 22, color: C.muted, alignment: "center" });
  addText(slide, "ОДИН РОБОТ", 1030, 285, 180, 30, { fontSize: 20, color: C.red, bold: true, alignment: "center" });
  addText(slide, "ESP32-S3\nXYZ · свет\nendstop · E-stop", 1030, 335, 180, 100, { fontSize: 22, color: C.muted, alignment: "center" });
  slide.shapes.connect(pc, pi, { kind: "elbow", fromSide: "right", toSide: "left", line: { style: "solid", fill: C.yellow, width: 2 }, head: { type: "triangle", width: "sm", length: "sm" } });
  slide.shapes.connect(pi, robot, { kind: "elbow", fromSide: "right", toSide: "left", line: { style: "solid", fill: C.red, width: 2 }, head: { type: "triangle", width: "sm", length: "sm" } });
  addBox(slide, 500, 535, 730, 72, "#2D291C", C.yellow, 14);
  addText(slide, "Сборка робота и проверка микроскопии — следующий этап", 525, 555, 680, 28, { fontSize: 19, color: C.yellow, bold: true, alignment: "center" });
  addNote(slide, "1:23–1:43. Показать Raspberry Pi 5 и объяснить, что ESP32-S3-робот пока является следующим этапом сборки.");
}

// 6. Conclusion
{
  const slide = baseSlide("Вывод", "Надёжность создаёт весь процесс", 6, "Кадр, контроль качества, раздельные наблюдения, решение и аудит.");
  addImage(slide, bytes.critical, "image/jpeg", 500, 250, 515, 330, { alt: "Критический размеченный снимок мазка", geometry: "roundRect", borderRadius: 18, fit: "cover" });
  addImage(slide, bytes.crop, "image/png", 1045, 320, 185, 185, { alt: "Фрагмент лейкоцита для ручной проверки", geometry: "roundRect", borderRadius: 18, fit: "cover" });
  addBox(slide, 1045, 250, 185, 52, C.red, C.red, 12);
  addText(slide, "ПРОВЕРКА", 1060, 264, 155, 24, { fontSize: 18, color: "#111111", bold: true, alignment: "center" });
  addBox(slide, 500, 605, 730, 54, C.surface, C.red, 14);
  addText(slide, "Сомнительный случай передаётся специалисту с полным пакетом доказательств.", 520, 618, 690, 28, { fontSize: 18, color: C.white, bold: true, alignment: "center" });
  addNote(slide, "1:43–1:55. Вернуться взглядом в камеру и произнести вывод. HemoScan не ставит автономный диагноз.");
}

const candidatePath = path.join(buildDir, "candidate.pptx");
await (await PresentationFile.exportPptx(presentation)).save(candidatePath);

const requirements = {
  explicitTotalSlideCount: 6,
  requiredNativeTableOwnerSlides: [],
  requiredNativeChartOwnerSlides: [4],
  materializeLiteralChartWorkbooks: true,
  fontPolicy: { basis: "design", families: [titleFont, bodyFont] },
  workspaceDir,
  candidatePath,
  finalPath,
  pythonExecutable: "C:/Users/arman/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe",
  integrityValidatorPath: path.join(skillDir, "container_tools/inspect_presentation_package_integrity.py"),
  layoutValidatorPath: path.join(skillDir, "container_tools/inspect_presentation_layout_geometry.py"),
  layoutArgs: ["--expected-slide-size-emu", "12192000,6858000", "--validate-heading-fit"],
  verifyArtifactToolImport: true,
  receiptPath: path.join(buildDir, "validation_v2.json"),
};
await finalizePresentation(requirements);
console.log(`FINAL_PPTX=${finalPath}`);
