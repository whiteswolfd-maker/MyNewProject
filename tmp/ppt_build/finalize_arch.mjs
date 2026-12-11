import fs from "node:fs/promises";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { FileBlob, PresentationFile } from "@oai/artifact-tool";

process.env.RUNTIME_NODE_MODULES =
  "C:/Users/work/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules";

const skillDir =
  "C:/Users/work/.codex/plugins/cache/openai-primary-runtime/presentations/26.905.11957/skills/presentations";
const workspaceDir = path.resolve(".");
const candidatePath = path.resolve(
  "tmp/ppt_build/arch_edit/图3_三网络架构_draft_v6.pptx",
);
const finalPath = path.resolve(
  "outputs/paper_figures_20261210/editable/图3_网络架构_三网络_论文最终可编辑_v2.pptx",
);
const sourcePath = path.resolve(
  "outputs/paper_figures_20261210/editable/图3_网络架构_论文式三网络_可编辑.pptx",
);
const stagingDir = path.resolve("tmp/ppt_build/finalizer_arch");
await fs.mkdir(stagingDir, { recursive: true });
await fs.mkdir(path.dirname(finalPath), { recursive: true });

const presentation = await PresentationFile.importPptx(
  await FileBlob.load(candidatePath),
);
const { finalizePresentation } = await import(
  pathToFileURL(
    path.join(skillDir, "container_tools/artifact_tool_utils.mjs"),
  ).href
);

const requirements = {
  explicitTotalSlideCount: 1,
  requiredNativeTableOwnerSlides: [],
  requiredNativeChartOwnerSlides: [],
};
const fontPolicy = {
  basis: "reference",
  families: ["Microsoft YaHei"],
  referencePath: sourcePath,
  referenceSha256:
    "89494715cf1ab2c4fc33a605ea8adfee70643f34bb09ddf1a3ba5206da0482e0",
};

const result = await finalizePresentation({
  ...requirements,
  workspaceDir,
  candidatePath,
  finalPath,
  pythonExecutable:
    "C:/Users/work/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe",
  integrityValidatorPath: path.join(
    skillDir,
    "container_tools/inspect_presentation_package_integrity.py",
  ),
  layoutValidatorPath: path.join(
    skillDir,
    "container_tools/inspect_presentation_layout_geometry.py",
  ),
  layoutArgs: [
    "--expected-slide-size-emu",
    "18097500,12858750",
    "--validate-bullet-geometry",
    "--validate-heading-fit",
  ],
  requiredNativeTableOwnerSlides: [],
  fontPolicy,
  verifyArtifactToolImport: true,
  receiptPath: path.join(
    stagingDir,
    "图3_网络架构_三网络_论文最终可编辑_v2.validation.json",
  ),
});

console.log(JSON.stringify(result, null, 2));
console.log(finalPath);
