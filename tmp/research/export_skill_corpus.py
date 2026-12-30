"""Export the reviewed 35-paper PMC corpus into the local figure-design skill."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RAW = json.loads((ROOT / "evidence_corpus_raw.json").read_text(encoding="utf-8"))
SKILL = Path.home() / ".codex" / "skills" / "top-journal-figure-design"
EXCLUDE = {"PMC4510973", "PMC4569716"}

NOTES = {
    "PMC8166023": "小多图流场快照采用蓝—白—红发散色标，参考/学习/差值共用对齐网格；右侧误差曲线细线、低对比网格，配色集中且不抢占流场主体。",
    "PMC5406137": "流程示意用黑框分区、淡彩色小流场和单条内嵌曲线；信息层级靠留白与边框而非大字，整体克制。",
    "PMC8531004": "多行工作流 + 稀疏条带/点图；红蓝低饱和双色只承担正负/数据密度语义，排布紧密但行间留白清楚。",
    "PMC8480920": "左架构、右结果；结果区用成对曲线和小误差条，细灰轴、同色实体/虚线对照，避免装饰性背景。",
    "PMC8020788": "示意图—显微图—定量图三段式；黑底荧光图作为独立视觉块，彩色文字/箭头只用于跨尺度定位。",
    "PMC10083563": "绿色荧光/速度与红色解剖结构建立稳定语义色；时间序列条带统一方向，比例尺和局部放大保持克制。",
    "PMC8849303": "大块纯色矩阵 + 红叉测量点 + 黑箭头，颜色仅三种；下部用表格化彩色示意重复编码案例，清楚而非写实。",
    "PMC11607081": "生成时空序列使用暗紫—洋红—橙—黄顺序色标，细窄色标与统一时刻标签；架构图用低饱和粉/蓝/黄分组。",
    "PMC13103377": "模块图是低饱和粉/蓝/绿/黄，结果图以深蓝曲线和细柱为主；任务分区明确，大量白色间隔。",
    "PMC13324421": "蓝/橙/粉柔和模块色贯穿全图，波形和置信带用同色半透明；颜色承担方法模块角色，不靠高饱和。",
    "PMC12057682": "3D 体渲染用低饱和蓝/红双色，流线与局部矢量放大统一方向编码；直方图用灰紫/米色，面板字母简洁。",
    "PMC10318955": "左侧粉/蓝机制图与右侧黑色观测点 + 同色置信带；两条数据序列靠明度/虚实冗余编码而非堆叠颜色。",
    "PMC10450849": "2×3 空间场小多图，近方形面板、每行右侧极窄色标，坐标范围统一；场图保持高信息密度但不加网格。",
    "PMC11929456": "纵向堆叠信号/误差场；主体用暖色顺序色标，绝对误差单独用深紫细色标，明确区分“量值图”和“误差图”。",
    "PMC13526859": "左右概念图 + 中部深蓝/青绿模块；重点用少量高饱和色突出，其余文字与连线为黑/灰。",
    "PMC13538607": "白底上仅保留少量黑/灰曲线和一条水平伪彩场；坐标轴极简，色彩只集中在被强调的场变量。",
    "PMC12572318": "2×2 小图采用低饱和红/蓝/绿/黄线，白底浅灰网格；图例不遮数据，标题放在各面板上方。",
    "PMC13103448": "地图/3D 地形与流向图用柔和底图 + 红黄蓝流线；右侧预测—参考散点以连续密度色标编码，层级清晰。",
    "PMC12757030": "流程模块用低饱和蓝/绿/紫，相关矩阵使用以 0 为中心的红—白—蓝发散色标，右侧细色标且标签极简。",
    "PMC6251871": "深蓝节点 + 浅蓝/青绿圆角模块，箭头与文字黑灰；大面积留白，无阴影和立体效果。",
    "PMC8971405": "实验示意左侧、定量曲线右侧；曲线使用紫/绿/青低饱和色、细线和小标记，面板字母轻量。",
    "PMC7048751": "光学光路用绿色线，重点对象用红框/红字；显微图保持灰阶，彩色只用于区域定位和放大关联。",
    "PMC5457031": "实验装置图与多时刻伪彩图并置；小尺寸时间条带使用蓝—青—黄顺序色标，阈值/时刻文字直接贴近相应图。",
    "PMC7274792": "峰形曲线按时间纵向错位堆叠，峰值颜色由蓝到紫再到暖色与时间语义一致；网格很淡、图例简洁。",
    "PMC7960726": "装置与灰度显微图只用灰阶，红/橙框与箭头完成局部定位；少量彩色提高扫读速度而不污染数据。",
    "PMC5908785": "装置示意 + 灰度射线图 + 彩色曲线/空心点；每类信息只占一个区域，色标细窄且刻度少。",
    "PMC9977172": "暗蓝圆形波场小多图共享右侧青—黄—红色标；行列变量/频率直接作为标题，布局规则像矩阵。",
    "PMC6420313": "以实验照片/装置示意为主，浅灰背景、低饱和装置色；文字与比例尺直接标注，不额外添加装饰。",
    "PMC6104062": "大量留白中安排示意与单个蓝白红涡旋场；示意箭头使用深灰/红色，颜色总数严格控制。",
    "PMC5440851": "多条宽幅时空场采用统一蓝—青—黄—红顺序色标，方格截图纵向堆叠；轴线轻，颜色连续区占主导但无渐变阴影。",
    "PMC5601458": "灰阶纹理作为底图，彩色只覆盖被分割/强调的区域；右侧细色标与散点拟合图使用相同语义色。",
    "PMC5724263": "灰度实验图 + 红蓝旋转方向符号；轨迹图使用多色细线但每类均有明确物理意义，白色背景不杂乱。",
    "PMC4942321": "规则涡旋阵列使用高对比蓝/红，黑色流线叠加；相邻曲线图保持纯白背景并只用黑/红/蓝线。",
    "PMC12577690": "3 列 × 多行小多图，统一细灰线、蓝/红两组预测曲线与低对比图例；无边框装饰，面板矩阵非常规整。",
    "PMC13101865": "左侧淡彩散点气泡图，右侧多列指标小图；低饱和绿/蓝/红/紫区分模型，统一坐标和细小图例。",
}


def short_authors(authors: list[str]) -> str:
    if not authors:
        return ""
    return authors[0] if len(authors) == 1 else f"{authors[0]} et al."


def main() -> None:
    papers = []
    for paper in RAW["papers"]:
        if paper["pmcid"] in EXCLUDE:
            continue
        figures = [
            {
                "label": fig.get("label", ""),
                "pmc_image_url": fig.get("image_url", ""),
            }
            for fig in paper.get("figures", [])
            if fig.get("image_url") and fig.get("label", "").lower().startswith("fig")
        ][:2]
        papers.append({
            "order": len(papers) + 1,
            "pmcid": paper["pmcid"],
            "pmc_url": f"https://pmc.ncbi.nlm.nih.gov/articles/{paper['pmcid']}/",
            "doi": paper["doi"],
            "journal": paper["journal"],
            "year": paper["year"],
            "title": paper["title"],
            "authors": paper["authors"],
            "theme": paper["theme"],
            "reviewed_figures": figures,
            "observed_design": NOTES[paper["pmcid"]],
        })
    payload = {
        "schema_version": 1,
        "review_date_local": "2026-12-15",
        "selection_boundary": (
            "35 open-access research articles published in Nature Communications, "
            "Science Advances, or PNAS. Two main figures per article were visually "
            "inspected in contact-sheet form. This is a design-pattern corpus, not "
            "a bibliography of the user's research topic."
        ),
        "journal_counts": dict(Counter(p["journal"] for p in papers)),
        "papers": papers,
    }
    refs = SKILL / "references"
    refs.mkdir(parents=True, exist_ok=True)
    (refs / "evidence_corpus.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        "# Evidence corpus: 35 top-journal figure examples",
        "",
        "Reviewed on 2026-12-15 from open-access PubMed Central full text. "
        "For each paper, two main figures were inspected as a contact sheet; "
        "this table records the transferable visual decision, not a claim that "
        "the paper used one universal style.",
        "",
        "Distribution: Nature Communications 16, Science Advances 12, PNAS 7. "
        "Structured records with figure links are in `evidence_corpus.json`.",
        "",
        "| # | Paper | Journal / year | Theme | Observed design pattern |",
        "|---:|---|---|---|---|",
    ]
    for paper in papers:
        author = short_authors(paper["authors"])
        citation = (
            f"{author} [{paper['title']}](https://doi.org/{paper['doi']}); "
            f"[PMC]({paper['pmc_url']})"
        ).replace("|", "\\|")
        note = paper["observed_design"].replace("|", "\\|")
        lines.append(
            f"| {paper['order']} | {citation} | {paper['journal']} / {paper['year']} "
            f"| {paper['theme']} | {note} |"
        )
    (refs / "evidence_corpus.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print("exported", len(papers), payload["journal_counts"], "to", refs)


if __name__ == "__main__":
    main()
