import fs from "node:fs/promises";
import path from "node:path";
import { pathToFileURL } from "node:url";

const workspaceDir = "F:/2-codex-coupled-handoff-pinn/pinn";
const skillDir =
  "C:/Users/work/.codex/plugins/cache/openai-primary-runtime/presentations/26.905.11957/skills/presentations";
const runtimeModules =
  "C:/Users/work/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules";
const runtimePython =
  "C:/Users/work/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe";
const tmpDir = path.join(workspaceDir, "tmp/fig03_editable_build");
const outputDir = path.join(workspaceDir, "outputs/paper_figures_20261210/editable");
const candidatePath = path.join(tmpDir, "candidate_paper_style.pptx");
const finalPath = path.join(
  outputDir,
  "图3_网络架构_论文式三网络_可编辑_v2.pptx",
);
const receiptPath = path.join(
  tmpDir,
  "图3_网络架构_论文式三网络_可编辑_v2.validation.json",
);
const FONT = "Microsoft YaHei";

process.env.RUNTIME_NODE_MODULES = runtimeModules;
const { finalizePresentation } = await import(
  pathToFileURL(
    path.join(skillDir, "container_tools/artifact_tool_utils.mjs"),
  ).href
);

await fs.mkdir(outputDir, { recursive: true });
const result = await finalizePresentation({
  workspaceDir,
  candidatePath,
  finalPath,
  pythonExecutable: runtimePython,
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
  explicitTotalSlideCount: 1,
  requiredNativeTableOwnerSlides: [],
  requiredNativeChartOwnerSlides: [],
  fontPolicy: {
    basis: "design",
    families: [FONT],
    scriptFonts: { ea: FONT },
  },
  verifyArtifactToolImport: true,
  receiptPath,
});

console.log(JSON.stringify(result, null, 2));
