"""
HTML report generation for flexible diaphragm analysis results.

Produces a single self-contained HTML file with embedded figures (base64 PNG)
using a Jinja2 template. No external assets required — suitable for email,
printing, or engineering submittal.

Optional PDF export via weasyprint (uncomment in requirements.txt to enable).

Reference: Breyer, Design of Wood Structures, Ch. 9
"""
from __future__ import annotations

import base64
import io
import os
from datetime import date
from typing import Dict, List, Optional

import matplotlib.pyplot as plt

from .analysis import SubDiaphragmResult
from .geometry import Diaphragm
from .loads import LateralLoad
from .shear_walls import ShearWallSchedule
from .visualization import (
    plot_diaphragm_geometry,
    plot_moment_diagram,
    plot_shear_diagram,
    plot_unit_shear_diagram,
    plot_wall_load_bar_chart,
)


def _figure_to_base64(fig: plt.Figure, dpi: int = 120) -> str:
    """
    Convert a matplotlib Figure to a base64-encoded PNG string.

    Parameters
    ----------
    fig : matplotlib Figure
    dpi : int  Resolution for the embedded image.

    Returns
    -------
    str  Base64 PNG string suitable for use in an HTML <img> src attribute.
    """
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    buf.seek(0)
    encoded = base64.b64encode(buf.read()).decode("utf-8")
    plt.close(fig)
    return f"data:image/png;base64,{encoded}"


def generate_html_report(
    diaphragm: Diaphragm,
    load: LateralLoad,
    results: List[SubDiaphragmResult],
    schedule: ShearWallSchedule,
    project_info: Optional[Dict[str, str]] = None,
    output_path: str = "diaphragm_report.html",
) -> str:
    """
    Render a Jinja2 HTML report with all analysis results and embedded figures.

    Parameters
    ----------
    diaphragm : Diaphragm
        Geometry definition.
    load : LateralLoad
        Applied load.
    results : List[SubDiaphragmResult]
        One result per sub-diaphragm.
    schedule : ShearWallSchedule
        Aggregated shear wall loads.
    project_info : dict, optional
        Keys: project_name, engineer, date, code_ref
    output_path : str
        File path for the output HTML file.

    Returns
    -------
    str  Absolute path to the written HTML file.
    """
    from jinja2 import Environment, FileSystemLoader

    if project_info is None:
        project_info = {}

    project_info.setdefault("project_name", "Unnamed Project")
    project_info.setdefault("engineer", "—")
    project_info.setdefault("date", date.today().strftime("%B %d, %Y"))
    project_info.setdefault("code_ref", "IBC 2021 / NDS 2018 / Breyer 8th Ed.")

    # Build figure base64 strings
    fig_geometry = plot_diaphragm_geometry(diaphragm)
    img_geometry = _figure_to_base64(fig_geometry)

    fig_wall_chart = plot_wall_load_bar_chart(schedule)
    img_wall_chart = _figure_to_base64(fig_wall_chart)

    sub_figures = []
    for result in results:
        fig_v = plot_shear_diagram(result)
        fig_m = plot_moment_diagram(result)
        fig_u = plot_unit_shear_diagram(result)
        sub_figures.append({
            "result": result,
            "img_shear": _figure_to_base64(fig_v),
            "img_moment": _figure_to_base64(fig_m),
            "img_unit_shear": _figure_to_base64(fig_u),
            "has_reentrant": result.reentrant_corner_dimension > 0,
        })

    # Wall schedule as list of dicts for template
    wall_rows = []
    for label, load_val in sorted(schedule.wall_loads.items()):
        length = schedule.wall_lengths.get(label, None)
        v_klf = schedule.unit_shears.get(label, None)
        import math
        wall_rows.append({
            "label": label,
            "load": f"{load_val:.3f}",
            "length": f"{length:.1f}" if length else "—",
            "v_klf": f"{v_klf:.4f}" if (v_klf and not math.isnan(v_klf)) else "—",
            "v_plf": f"{v_klf * 1000:.1f}" if (v_klf and not math.isnan(v_klf)) else "—",
        })

    # Locate templates directory relative to this file
    templates_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "templates",
    )
    env = Environment(loader=FileSystemLoader(templates_dir))
    template = env.get_template("report_template.html")

    html = template.render(
        project_info=project_info,
        diaphragm=diaphragm,
        load=load,
        sub_figures=sub_figures,
        wall_rows=wall_rows,
        img_geometry=img_geometry,
        img_wall_chart=img_wall_chart,
        shape_label=diaphragm.shape.capitalize(),
    )

    output_path = os.path.abspath(output_path)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)

    return output_path


def generate_pdf_report(
    html_path: str,
    pdf_path: str = "diaphragm_report.pdf",
) -> Optional[str]:
    """
    Convert the generated HTML report to PDF using weasyprint.

    Requires weasyprint to be installed (uncomment in requirements.txt).
    Prints a warning and returns None if weasyprint is not available.

    Parameters
    ----------
    html_path : str  Path to the HTML file generated by generate_html_report().
    pdf_path : str   Output PDF file path.

    Returns
    -------
    str or None  Absolute path to the PDF file, or None if weasyprint is absent.
    """
    try:
        import weasyprint
    except ImportError:
        print(
            "weasyprint is not installed. "
            "Uncomment 'weasyprint' in requirements.txt and run pip install -r requirements.txt."
        )
        return None

    pdf_path = os.path.abspath(pdf_path)
    weasyprint.HTML(filename=html_path).write_pdf(pdf_path)
    return pdf_path
