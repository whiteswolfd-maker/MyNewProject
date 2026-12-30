"""Build a local, traceable corpus of figures from open-access papers."""
from __future__ import annotations

import concurrent.futures
import io
import json
import re
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


PAPERS = [
    ("PMC8166023", "amr-ml-cfd"),
    ("PMC5406137", "pde-discovery"),
    ("PMC8531004", "pinn-governing-equations"),
    ("PMC8480920", "physics-informed-deeponet"),
    ("PMC8020788", "ai-velocimetry"),
    ("PMC10083563", "ai-velocimetry-perivascular"),
    ("PMC8849303", "pinn-materials"),
    ("PMC11607081", "neural-field-turbulence"),
    ("PMC13103377", "generative-superresolution-sparse-flow"),
    ("PMC13324421", "fundiff-function-spaces"),
    ("PMC12057682", "aivt-turbulence-kan"),
    ("PMC10318955", "sciml-complex-fluids"),
    ("PMC10450849", "lagrangian-les"),
    ("PMC11929456", "heat-flux-closure"),
    ("PMC13526859", "lattice-boltzmann-neural-operator"),
    ("PMC13538607", "symmetry-pde-pinn"),
    ("PMC12572318", "pinn-architecture-discovery"),
    ("PMC13103448", "wind-field-reconstruction"),
    ("PMC12757030", "atmospheric-data-assimilation"),
    ("PMC6251871", "koopman-dynamics"),
    ("PMC8971405", "drop-impact-shock"),
    ("PMC7048751", "mhz-shock-holography"),
    ("PMC5457031", "shock-fracture-tantalum"),
    ("PMC7274792", "laser-shocked-iron"),
    ("PMC7960726", "xfel-shockwaves"),
    ("PMC5908785", "rayleigh-taylor-astrophysics"),
    ("PMC4569716", "turbulent-shocklets"),
    ("PMC9977172", "shear-shock-haptics"),
    ("PMC6420313", "underwater-plasma-cavitation"),
    ("PMC6104062", "active-nematics"),
    ("PMC5440851", "active-nematics-turbulence"),
    ("PMC5601458", "active-turbulence-interfaces"),
    ("PMC5724263", "spin-vortex-turbulence"),
    ("PMC4510973", "laser-chimeras"),
    ("PMC4942321", "active-micromachines"),
    ("PMC12577690", "fuxi-ensemble-weather"),
    ("PMC13101865", "archesweathergen"),
]

ROOT = Path(__file__).resolve().parent
FIG_ROOT = ROOT / "figures"
USER_AGENT = "Mozilla/5.0 (scientific figure corpus research)"


def fetch(url: str, timeout: int = 45) -> bytes:
    last = None
    for attempt in range(3):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except Exception as error:  # pragma: no cover - network retries
            last = error
            time.sleep(1.0 + attempt)
    raise RuntimeError(f"failed to fetch {url}: {last}")


def text(element) -> str:
    if element is None:
        return ""
    return " ".join("".join(element.itertext()).split())


def load_metadata() -> dict[str, dict]:
    records: dict[str, dict] = {}
    for start in range(0, len(PAPERS), 8):
        chunk = PAPERS[start:start + 8]
        ids = ",".join(item[0].removeprefix("PMC") for item in chunk)
        url = (
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
            f"?db=pmc&id={ids}&retmode=xml"
        )
        root = ET.fromstring(fetch(url, timeout=60))
        for article in root.findall(".//article"):
            pmc_node = article.find(".//article-id[@pub-id-type='pmcid']")
            if pmc_node is None:
                pmc_id = ""
            else:
                raw_pmc = text(pmc_node)
                pmc_id = raw_pmc if raw_pmc.startswith("PMC") else "PMC" + raw_pmc
            doi_node = article.find(".//article-id[@pub-id-type='doi']")
            journal = text(article.find(".//journal-title"))
            title = text(article.find(".//article-title"))
            year = ""
            for path in (
                ".//pub-date[@pub-type='ppub']/year",
                ".//pub-date[@date-type='pub']/year",
                ".//pub-date/year",
            ):
                node = article.find(path)
                if node is not None and text(node):
                    year = text(node)
                    break
            authors = []
            for contribution in article.findall(".//contrib[@contrib-type='author']"):
                surname = text(contribution.find(".//surname"))
                given = text(contribution.find(".//given-names"))
                if surname:
                    authors.append(f"{surname}, {given}".strip(", "))
            figures = []
            for fig in article.findall(".//fig"):
                graphic = fig.find(".//graphic")
                href = ""
                if graphic is not None:
                    href = (
                        graphic.attrib.get(
                            "{http://www.w3.org/1999/xlink}href", ""
                        )
                        or graphic.attrib.get("href", "")
                    )
                figures.append({
                    "id": fig.attrib.get("id", ""),
                    "label": text(fig.find("label")),
                    "caption": text(fig.find("caption")),
                    "href": href,
                })
            records[pmc_id] = {
                "pmcid": pmc_id,
                "doi": text(doi_node),
                "journal": journal,
                "year": year,
                "title": title,
                "authors": authors,
                "figures": figures,
            }
    return records


def html_figures(pmcid: str) -> list[str]:
    result = []
    for attempt in range(5):
        page = fetch(
            f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/", timeout=35
        ).decode("utf-8", "replace")
        result = []
        for tag in re.findall(r"<img[^>]+>", page, re.IGNORECASE):
            if re.search(r'class="[^"]*graphic', tag, re.IGNORECASE):
                match = re.search(r'src="([^"]+)"', tag, re.IGNORECASE)
                if match:
                    result.append(match.group(1).replace("&amp;", "&"))
        if result:
            break
        time.sleep(1.0 + attempt)
    return result


def download_figure(item: tuple[str, str, str]) -> tuple[str, str, int] | None:
    pmcid, figure_id, url = item
    try:
        data = fetch(url, timeout=45)
        image = Image.open(io.BytesIO(data)).convert("RGB")
        # Keep originals readable but bounded for reliable contact-sheet review.
        image.thumbnail((1500, 1500), Image.Resampling.LANCZOS)
        FIG_ROOT.mkdir(parents=True, exist_ok=True)
        target = FIG_ROOT / f"{pmcid}_{figure_id}.jpg"
        image.save(target, quality=90)
        return pmcid, str(target), image.width * image.height
    except Exception as error:
        print("figure failed", pmcid, figure_id, error)
        return None


def contact_sheets(files: list[Path], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    font = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 18)
    cols, rows = 3, 2
    tile_w, tile_h = 700, 560
    for start in range(0, len(files), cols * rows):
        canvas = Image.new("RGB", (cols * tile_w, rows * tile_h), "white")
        draw = ImageDraw.Draw(canvas)
        for offset, path in enumerate(files[start:start + cols * rows]):
            col, row = offset % cols, offset // cols
            x0, y0 = col * tile_w, row * tile_h
            image = Image.open(path).convert("RGB")
            image.thumbnail((tile_w - 24, tile_h - 54), Image.Resampling.LANCZOS)
            x = x0 + (tile_w - image.width) // 2
            y = y0 + 38 + (tile_h - 50 - image.height) // 2
            canvas.paste(image, (x, y))
            draw.rectangle(
                [x0, y0, x0 + tile_w - 1, y0 + tile_h - 1],
                outline="#b0b0b0",
                width=1,
            )
            draw.text((x0 + 10, y0 + 10), path.stem, fill="#111111", font=font)
        target = out_dir / f"sheet_{start // (cols * rows) + 1:02d}.jpg"
        canvas.save(target, quality=92)
        print("sheet", target)


def main() -> None:
    records = load_metadata()
    print("metadata records", len(records))
    missing = [pmcid for pmcid, _ in PAPERS if pmcid not in records]
    if missing:
        print("missing metadata", missing)
    tasks = []
    html_failures = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        futures = {pool.submit(html_figures, pmcid): pmcid for pmcid, _ in PAPERS}
        for future in concurrent.futures.as_completed(futures):
            pmcid = futures[future]
            try:
                urls = future.result()
            except Exception as error:
                html_failures.append((pmcid, str(error)))
                continue
            record = records.get(pmcid, {})
            for fig, url in zip(record.get("figures", []), urls):
                fig["image_url"] = url
                tasks.append((pmcid, fig.get("id", "fig"), url))

    # Download at most two representative main figures per paper.
    chosen = []
    for pmcid, _ in PAPERS:
        figs = [
            fig for fig in records.get(pmcid, {}).get("figures", [])
            if fig.get("image_url")
            and len(fig.get("caption", "")) >= 20
            and fig.get("label", "").lower().startswith("fig")
        ]
        for fig in figs[:2]:
            chosen.append((pmcid, fig.get("id", "fig"), fig["image_url"]))
    print("download tasks", len(chosen))
    downloaded = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        for result in pool.map(download_figure, chosen):
            if result:
                downloaded.append(result)
    print("downloaded", len(downloaded), "html failures", len(html_failures))
    for record in records.values():
        for fig in record.get("figures", []):
            local = FIG_ROOT / f"{record['pmcid']}_{fig.get('id', 'fig')}.jpg"
            if local.exists():
                fig["local_path"] = str(local.relative_to(ROOT))
    output = {
        "source_note": (
            "Open-access main figures retrieved from PubMed Central HTML; "
            "captions and bibliographic metadata from NCBI efetch XML."
        ),
        "papers": [
            {
                "theme": theme,
                **records[pmcid],
            }
            for pmcid, theme in PAPERS
            if pmcid in records
        ],
    }
    (ROOT / "evidence_corpus_raw.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    files = sorted(FIG_ROOT.glob("*.jpg"))
    contact_sheets(files, ROOT / "contact_sheets")
    print("papers", len(output["papers"]), "figures", len(files))


if __name__ == "__main__":
    main()
