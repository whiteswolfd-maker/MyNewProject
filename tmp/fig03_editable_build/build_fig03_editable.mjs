import fs from "node:fs/promises";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { Presentation, PresentationFile } from "@oai/artifact-tool";

const workspaceDir = "F:/2-codex-coupled-handoff-pinn/pinn";
const skillDir =
  "C:/Users/work/.codex/plugins/cache/openai-primary-runtime/presentations/26.905.11957/skills/presentations";
const tmpDir = path.join(workspaceDir, "tmp/fig03_editable_build");
const candidatePath = path.join(tmpDir, "candidate_paper_style.pptx");
const previewPath = path.join(tmpDir, "slide-paper-style.png");
const FONT = "Microsoft YaHei";

const C = {
  ink: "#111111",
  gray: "#707070",
  grid: "#9E9E9E",
  greenFill: "#D5E8D4",
  greenLine: "#82B366",
  blueFill: "#DAE8FC",
  blueLine: "#6C8EBF",
  redFill: "#F8CECC",
  redLine: "#B85450",
  purpleFill: "#E1D5E7",
  purpleLine: "#9673A6",
};

const presentation = Presentation.create({
  slideSize: { width: 1900, height: 1350 },
});
const slide = presentation.slides.add();
slide.background.fill = "#FFFFFF";

function styleText(shape, text, options = {}) {
  shape.text = text;
  shape.text.style = {
    typeface: FONT,
    fontSize: options.fontSize ?? 16,
    bold: options.bold ?? false,
    color: options.color ?? C.ink,
    alignment: options.align ?? "center",
    autoFit: "none",
  };
  shape.text.verticalAlignment = options.valign ?? "middle";
  return shape;
}

function box(name, left, top, width, height, text, options = {}) {
  const shape = slide.shapes.add({
    geometry: "roundRect",
    name,
    position: { left, top, width, height },
    fill: options.fill ?? "white",
    line: {
      style: options.dashed ? "dashed" : "solid",
      fill: options.line ?? C.ink,
      width: options.lineWidth ?? 2,
    },
    borderRadius: options.radius ?? 10,
  });
  styleText(shape, text, options);
  return shape;
}

function label(name, left, top, width, height, text, options = {}) {
  const shape = slide.shapes.add({
    geometry: "textbox",
    name,
    position: { left, top, width, height },
    fill: "none",
    line: { style: "solid", fill: "none", width: 0 },
  });
  styleText(shape, text, options);
  return shape;
}

function circle(name, left, top, diameter = 25) {
  return slide.shapes.add({
    geometry: "ellipse",
    name,
    position: { left, top, width: diameter, height: diameter },
    fill: "white",
    line: { style: "solid", fill: C.ink, width: 1.5 },
  });
}

function connect(
  from,
  to,
  options = {},
) {
  const connector = slide.shapes.connect(from, to, {
    kind: options.kind ?? "straight",
    fromSide: options.fromSide ?? "right",
    toSide: options.toSide ?? "left",
    line: {
      style: options.dashed ? "dashed" : "solid",
      fill: options.color ?? C.ink,
      width: options.width ?? 2,
    },
    head: undefined,
    tail: options.arrow === false
      ? undefined
      : { type: "triangle", width: "med", length: "med" },
  });
  if (options.front) connector.bringToFront();
  return connector;
}

function addLegend(left, top) {
  label("legend-title", left, top, 180, 32, "图例", {
    fontSize: 18, bold: true, align: "left",
  });
  const y0 = top + 55;
  const rows = [
    ["legend-neuron", "circle", "神经元"],
    ["legend-data", "data", "观测 / 标签"],
    ["legend-input", "input", "网络输入"],
    ["legend-prediction", "prediction", "网络预测"],
    ["legend-derivative", "derivative", "自动微分 / 约束"],
    ["legend-equation", "equation", "方程 / 边界 / 初值"],
    ["legend-loss", "loss", "损失函数"],
  ];
  rows.forEach(([name, kind, text], index) => {
    const y = y0 + index * 62;
    if (kind === "circle") {
      slide.shapes.add({
        geometry: "ellipse",
        name,
        position: { left, top: y, width: 27, height: 27 },
        fill: "white",
        line: { style: "solid", fill: C.ink, width: 1.5 },
      });
    } else {
      const palette = {
        data: ["white", C.ink, false],
        input: [C.greenFill, C.greenLine, true],
        prediction: [C.blueFill, C.blueLine, true],
        derivative: [C.redFill, C.redLine, true],
        equation: [C.purpleFill, C.purpleLine, true],
        loss: ["white", C.ink, false],
      };
      const [fill, line, dashed] = palette[kind];
      slide.shapes.add({
        geometry: "roundRect",
        name,
        position: { left, top: y, width: 32, height: 27 },
        fill,
        line: { style: dashed ? "dashed" : "solid", fill: line, width: 2 },
        borderRadius: 5,
      });
    }
    label(`${name}-label`, left + 48, y - 3, 180, 34, text, {
      fontSize: 16, align: "left",
    });
  });
}

function addMLP({
  prefix,
  left,
  top,
  width,
  height,
  columns = 2,
  nodes = 4,
  labelText,
}) {
  const container = slide.shapes.add({
    geometry: "roundRect",
    name: `${prefix}-container`,
    position: { left, top, width, height },
    fill: "none",
    line: { style: "dashed", fill: C.grid, width: 2 },
    borderRadius: 12,
  });
  label(`${prefix}-label`, left + 12, top + 8, width - 24, 30, labelText, {
    fontSize: 16, bold: true,
  });

  const diameter = 24;
  const xPositions = Array.from(
    { length: columns },
    (_, i) => left + 60 + i * Math.max(100, (width - 130) / Math.max(1, columns - 1)),
  );
  const availableTop = top + 52;
  const availableHeight = height - 75;
  const yPositions = Array.from(
    { length: nodes },
    (_, i) => availableTop + (availableHeight - diameter) * (i / Math.max(1, nodes - 1)),
  );
  const cols = xPositions.map((x, columnIndex) =>
    yPositions.map((y, nodeIndex) =>
      circle(`${prefix}-n${columnIndex}-${nodeIndex}`, x, y, diameter)
    )
  );

  for (let columnIndex = 0; columnIndex + 1 < cols.length; columnIndex += 1) {
    for (const source of cols[columnIndex]) {
      for (const target of cols[columnIndex + 1]) {
        connect(source, target, {
          color: C.grid,
          width: 1,
          arrow: false,
        });
      }
    }
  }

  label(`${prefix}-ellipsis`, left + width / 2 - 15, top + height / 2 - 15,
    30, 40, "⋮", { fontSize: 24, color: C.ink });
  return { container, first: cols[0], last: cols[cols.length - 1] };
}

// ============================================================================
// AirNet
// ============================================================================
label("main-title", 38, 18, 680, 42, "三网络 PINN 架构", {
  fontSize: 24, bold: true, align: "left",
});
label("air-title", 38, 76, 880, 34,
  "① AirNet｜流场网络：输入 (ζ, τ)，输出 (ρ, u, p)", {
    fontSize: 20, bold: true, align: "left",
  });

const airInput = box("air-input", 55, 150, 125, 125, "ζ\n\nτ(t)", {
  fill: C.greenFill, line: C.greenLine, dashed: true, fontSize: 20,
});
const airMLP = addMLP({
  prefix: "air", left: 225, top: 118, width: 360, height: 205,
  labelText: "AirNet：10 个隐藏层 × 64",
});
const airPred = box("air-output", 630, 150, 110, 125, "ρ\n\n u\n\n p", {
  fill: C.blueFill, line: C.blueLine, dashed: true, fontSize: 19,
});
const airDeriv = box("air-autodiff", 785, 153, 125, 120,
  "自动微分\n\n∂/∂t\n∂/∂ζ", {
    fill: C.redFill, line: C.redLine, dashed: true, fontSize: 17,
  });
const airPhysics = box("air-physics", 955, 125, 225, 155,
  "Euler 方程\n质量 / 动量 / 能量\n\n界面条件 · 激波边界", {
    fill: C.purpleFill, line: C.purpleLine, dashed: true, fontSize: 16,
  });
const airLoss = box("air-loss", 1225, 150, 205, 125,
  "L_air\nλdL_data + λpL_PDE\n+ L_interface + L_shock", {
    fill: "white", line: C.ink, lineWidth: 2, fontSize: 15,
  });
const airData = box("air-data", 1480, 120, 175, 76,
  "ALE 数据\nρ, u, p", {
    fill: "white", line: C.ink, fontSize: 15,
  });

connect(airInput, airMLP.container);
connect(airMLP.container, airPred);
connect(airPred, airDeriv);
connect(airDeriv, airPhysics);
connect(airPhysics, airLoss);
connect(airData, airLoss, { fromSide: "bottom", toSide: "top" });

// ============================================================================
// ContactNet
// ============================================================================
label("contact-title", 38, 390, 880, 34,
  "② ContactNet｜直接预测内侧边界：与 ShockNet 使用同构 MLP", {
    fontSize: 20, bold: true, align: "left",
  });
const contactInput = box("contact-input", 55, 535, 125, 95, "τ(t)", {
  fill: C.greenFill, line: C.greenLine, dashed: true, fontSize: 20,
});
const contactMLP = addMLP({
  prefix: "contact", left: 225, top: 465, width: 360, height: 220,
  labelText: "同构边界 MLP",
});
const contactRaw = box("contact-radius", 630, 535, 110, 95, "Rc", {
  fill: C.blueFill, line: C.blueLine, dashed: true, fontSize: 20,
});
const contactDeriv = box("contact-derivative", 780, 535, 185, 95,
  "自动微分\n\nRcd = dRc/dt", {
    fill: C.redFill, line: C.redLine, dashed: true, fontSize: 16,
  });
const contactData = box("contact-data", 1000, 455, 180, 78,
  "接触区间标签\n[Rc⁻, Rc⁺]", {
    fill: "white", line: C.ink, fontSize: 15,
  });
const contactLoss = box("contact-loss", 1210, 500, 245, 125,
  "L_contact\nL_interval + L_interface_eq\n+ L_IC", {
    fill: "white", line: C.ink, fontSize: 15,
  });

connect(contactInput, contactMLP.container);
connect(contactMLP.container, contactRaw);
connect(contactRaw, contactDeriv);
connect(contactDeriv, contactLoss);
connect(contactData, contactLoss);
// ============================================================================
// ShockNet
// ============================================================================
label("shock-title", 38, 775, 880, 34,
  "③ ShockNet｜外侧边界：与 ContactNet 使用同构 MLP", {
    fontSize: 20, bold: true, align: "left",
  });
const shockInput = box("shock-input", 55, 920, 125, 95, "τ(t)", {
  fill: C.greenFill, line: C.greenLine, dashed: true, fontSize: 20,
});
const shockMLP = addMLP({
  prefix: "shock", left: 225, top: 850, width: 360, height: 220,
  labelText: "同构边界 MLP",
});
const shockOut = box("shock-output", 630, 920, 110, 95, "Rs", {
  fill: C.blueFill, line: C.blueLine, dashed: true, fontSize: 20,
});
const shockDeriv = box("shock-derivative", 785, 900, 185, 135,
  "自动微分\n\nDs = dRs/dt", {
    fill: C.redFill, line: C.redLine, dashed: true, fontSize: 17,
  });
const shockData = box("shock-data", 1015, 830, 185, 78,
  "ALE 激波轨迹\nRs(t)", {
    fill: "white", line: C.ink, fontSize: 15,
  });
const shockPhysics = box("shock-physics", 1015, 930, 205, 115,
  "激波约束\n初值 / 单调性 / RH / PDE", {
    fill: C.purpleFill, line: C.purpleLine, dashed: true, fontSize: 15,
  });
const shockLoss = box("shock-loss", 1260, 895, 225, 145,
  "L_shock\nL_data + L_IC\n+ L_RH + L_PDE", {
    fill: "white", line: C.ink, fontSize: 15,
  });

connect(shockInput, shockMLP.container);
connect(shockMLP.container, shockOut);
connect(shockOut, shockDeriv);
connect(shockDeriv, shockPhysics);
connect(shockData, shockLoss);
connect(shockPhysics, shockLoss);

const geometryMap = box("geometry-map", 965, 760, 275, 72,
  "ζ = (r − Rc) / (Rs − Rc)\ndetach(Rc), detach(Rs)", {
    fill: "white", line: C.ink, fontSize: 15,
  });
connect(contactRaw, geometryMap, {
  kind: "elbow", fromSide: "bottom", toSide: "top",
  dashed: true, color: C.gray, width: 2,
});
connect(shockOut, geometryMap, {
  kind: "elbow", fromSide: "top", toSide: "bottom",
  dashed: true, color: C.gray, width: 2,
});
connect(geometryMap, airInput, {
  kind: "elbow3", fromSide: "left", toSide: "bottom",
  dashed: true, color: C.gray, width: 2,
});
// Loss and optimization contract
label("total-loss", 55, 1284, 1350, 32,
  "L = L_air + L_contact + L_shock；跨网络值 detach，三个常驻 Adam 分别更新", {
    fontSize: 17, bold: true, align: "left",
  });
label("gradient-contract", 55, 1318, 1450, 28,
  "θ_air ← L_air；θ_contact ← L_contact；θ_shock ← L_shock", {
    fontSize: 15, color: C.gray, align: "left",
  });

addLegend(1668, 110);

slide.speakerNotes.textFrame.setText(
  "本页所有矩形、圆形、连接线、箭头和文字均为原生 PowerPoint 对象，"
  + "未嵌入位图。可直接选中删除、移动、修改文字或改颜色。"
);

await fs.mkdir(tmpDir, { recursive: true });
await (await PresentationFile.exportPptx(presentation)).save(candidatePath);
const preview = await presentation.export({ slide, format: "png", scale: 1 });
await fs.writeFile(previewPath, new Uint8Array(await preview.arrayBuffer()));
const layout = await slide.export({ format: "layout" });
await fs.writeFile(
  path.join(tmpDir, "slide-1.layout.json"),
  await layout.text(),
);

console.log(JSON.stringify({ candidatePath, previewPath }, null, 2));
