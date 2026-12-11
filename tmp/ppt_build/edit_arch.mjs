import fs from "node:fs/promises";
import path from "node:path";
import { FileBlob, PresentationFile } from "@oai/artifact-tool";

const sourcePath = path.resolve(
  "outputs/paper_figures_20261210/editable/图3_网络架构_论文式三网络_可编辑.pptx",
);
const outputDir = path.resolve("tmp/ppt_build/arch_edit");
const candidatePath = path.join(outputDir, "图3_三网络架构_draft_v6.pptx");
await fs.mkdir(outputDir, { recursive: true });

const presentation = await PresentationFile.importPptx(
  await FileBlob.load(sourcePath),
);

const updates = [
  {
    id: "sh/wvyh8rqx",
    text: "三网络 PINN 架构｜直接边界预测",
  },
  {
    id: "sh/547294r6",
    text: "① AirNet｜流场网络：输入 (ζ, τ)，输出 (ρ, u, p)",
  },
  {
    id: "sh/65g3298r",
    text: "AirNet：10×64 | 输入 (ζ, τ)",
    fontSize: 22,
  },
  {
    id: "sh/i1gje90j",
    text: "L_air\nλd·L_data + λp·L_PDE\n+ L_interface + L_RH",
    fontSize: 18,
  },
  {
    id: "sh/14fyhgbe",
    text: "② ContactNet｜直接预测 Rc，与 ShockNet 同构且参数独立",
  },
  {
    id: "sh/mpozalcz",
    text: "50×5 MLP + 线性残差 | 输入 τ",
    fontSize: 21,
  },
  {
    id: "sh/7q1kfudo",
    text: "Rc\nR0·f_c(τ)",
    fontSize: 20,
  },
  {
    id: "sh/ylsjipw7",
    text: "L_contact\nλp·L_PDE + L_interface\n+ L_interval\n+ L_IC + w_s·L_PCHIP",
    fontSize: 17,
  },
  {
    id: "sh/rehk7e50",
    text: "Rc < Rs 由界面条件和接触区间数据维持，不设输出硬约束或额外排序惩罚",
    fontSize: 20,
  },
  {
    id: "sh/qd8jy94v",
    text: "③ ShockNet｜直接预测 Rs，Ds 由自动微分得到",
  },
  {
    id: "sh/3ahk3u54",
    text: "50×5 MLP + 线性残差 | 输入 τ",
    fontSize: 21,
  },
  {
    id: "sh/pgzax4jm",
    text: "Rs\nR0·f_s(τ)",
    fontSize: 20,
  },
  {
    id: "sh/2d8rm9kb",
    text: "物理稳定项\nD_s > c∞ / 单调性\nRH 边界 / Euler-PDE",
    fontSize: 20,
  },
  {
    id: "sh/dkja1ojy",
    text: "L_shock\nL_data + L_IC + L_RH + L_PDE\n+ wv·L_speed + wm·L_mono",
    fontSize: 18,
  },
  {
    id: "sh/lsja54ra",
    text: "ζ = (r − Rc) / (Rs − Rc)\nRc、Rs、Ds 跨网络 detach",
    fontSize: 20,
  },
  {
    id: "sh/tw3a94rm",
    text: "L = L_air + L_contact + L_shock；每项只更新所属网络，三个 Adam 常驻",
  },
  {
    id: "sh/6tsbypsv",
    text: "R0 仅作半径输出尺度，不是网络输入；θ_air ← L_air，θ_contact ← L_contact，θ_shock ← L_shock",
    fontSize: 20,
  },
];

for (const update of updates) {
  const shape = presentation.resolve(update.id);
  shape.text = update.text;
  if (update.fontSize !== undefined) {
    shape.text.fontSize = update.fontSize;
  }
}

const notes = presentation.resolve("nt/y90nupkv");
notes.text = [
  "本页所有矩形、圆形、连接线、箭头和文字均为原生 PowerPoint 对象，未嵌入位图。",
  "ContactNet 和 ShockNet 的 R0 只作为物理半径输出尺度，不作为 MLP 输入特征。",
  "Rc 和 Rs 均由时间网络直接预测，速度由自动微分得到。",
  "跨网络边界值在损失中 detach，三个常驻 Adam 分别更新 AirNet、ContactNet 和 ShockNet。",
].join("\n");

await (await PresentationFile.exportPptx(presentation)).save(candidatePath);

const slide = presentation.slides.getItem(0);
const preview = await presentation.export({
  slide,
  format: "png",
  scale: 2,
});
await fs.writeFile(
  path.join(outputDir, "slide-1.png"),
  new Uint8Array(await preview.arrayBuffer()),
);
const layout = await slide.export({ format: "layout" });
await fs.writeFile(
  path.join(outputDir, "slide-1.layout.json"),
  await layout.text(),
  "utf8",
);
const snapshot = await presentation.inspect({
  kind: "slide,textbox,shape,notes,layout",
  maxChars: 30000,
});
await fs.writeFile(
  path.join(outputDir, "snapshot.ndjson"),
  snapshot.ndjson,
  "utf8",
);
console.log(candidatePath);
