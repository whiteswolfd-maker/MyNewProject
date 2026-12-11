import fs from "node:fs/promises";
import path from "node:path";
import { FileBlob, PresentationFile } from "@oai/artifact-tool";

const finalPath =
  "F:/2-codex-coupled-handoff-pinn/pinn/outputs/paper_figures_20261210/editable/"
  + "图3_网络架构_论文式三网络_可编辑.pptx";
const outPath =
  "F:/2-codex-coupled-handoff-pinn/pinn/tmp/fig03_editable_build/final-paper-style.png";
const presentation = await PresentationFile.importPptx(
  await FileBlob.load(finalPath),
);
const snapshot = await presentation.inspect({
  kind: "slide,textbox,shape,image,table,chart,notes",
  maxChars: 12000,
});
const slide = presentation.slides.getItem(0);
const preview = await presentation.export({
  slide,
  format: "png",
  scale: 1,
});
await fs.writeFile(outPath, new Uint8Array(await preview.arrayBuffer()));
await fs.writeFile(
  path.join(path.dirname(outPath), "final.inspect.ndjson"),
  snapshot.ndjson,
);
console.log(outPath);
