import fs from "node:fs/promises";
import path from "node:path";
import { FileBlob, PresentationFile } from "@oai/artifact-tool";

const sourcePath = path.resolve(
  "outputs/paper_figures_20261210/editable/图3_网络架构_三网络_论文最终可编辑_v2.pptx",
);
const outputDir = path.resolve("tmp/ppt_build/final_arch_review");
await fs.mkdir(outputDir, { recursive: true });

const presentation = await PresentationFile.importPptx(
  await FileBlob.load(sourcePath),
);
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
  kind: "deck,slide,textbox,shape,image,table,chart,notes",
  maxChars: 30000,
});
await fs.writeFile(
  path.join(outputDir, "snapshot.ndjson"),
  snapshot.ndjson,
  "utf8",
);
console.log(snapshot.ndjson);
