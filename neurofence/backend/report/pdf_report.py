"""Offline forensic PDF report builder (ReportLab) and scan history store."""

from __future__ import annotations

import json
import math
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence
from xml.sax.saxutils import escape

from reportlab.graphics.shapes import Drawing, Line, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from backend.models import (
    DetectionReport,
    HeatmapPayload,
    ModelMetadata,
    SandboxChecks,
    ScanHistoryEntry,
    ScanVerdict,
)
from backend.tracker.stats import LazyBaselineReader

_DARK_HEADER = colors.HexColor("#0E141B")
_BORDER_GRAY = colors.HexColor("#CBD5E1")
_ROW_ALT = colors.HexColor("#F8FAFC")
_CYAN = colors.HexColor("#0891B2")
_CYAN_LIGHT = colors.HexColor("#4DD0E1")
_DANGER = colors.HexColor("#DC2626")
_DANGER_LIGHT = colors.HexColor("#FF6B5E")
_SUCCESS = colors.HexColor("#059669")
_AMBER = colors.HexColor("#D97706")
_MUTED = colors.HexColor("#475569")
_INK = colors.HexColor("#0F172A")


def _build_distribution_drawing(
    bin_edges: Sequence[float],
    counts: Sequence[int],
    *,
    spike_value: float | None = None,
    title: str = "Activation Energy Distribution (log1p frequency)",
    spike_label: str = "",
) -> Drawing:
    """Create a vector ReportLab Drawing of the activation histogram with red outlier spike."""
    width = 480
    height = 175
    drawing = Drawing(width, height)

    # Subtle chart frame
    drawing.add(Rect(0, 0, width, height, fillColor=colors.HexColor("#F8FAFC"), strokeColor=_BORDER_GRAY, strokeWidth=0.75))
    drawing.add(String(12, height - 18, title, fontName="Helvetica-Bold", fontSize=9.5, fillColor=_INK))

    if not counts:
        drawing.add(String(width / 2 - 60, height / 2, "No histogram bins recorded", fontName="Helvetica", fontSize=9, fillColor=_MUTED))
        return drawing

    left, bottom, right, top = 26, 28, 16, 30
    plot_w = width - left - right
    plot_h = height - bottom - top

    # Locate outlier bin if a spike value is supplied
    spike_idx: int | None = None
    if spike_value is not None and len(bin_edges) >= 2:
        for idx in range(len(counts)):
            lo = float(bin_edges[idx])
            hi = float(bin_edges[idx + 1]) if idx + 1 < len(bin_edges) else float("inf")
            if lo <= spike_value < hi or (idx == len(counts) - 1 and spike_value >= lo):
                spike_idx = idx
                break

    scaled = [math.log1p(max(0, int(c))) for c in counts]
    max_s = max(max(scaled), 1e-6)
    n_bins = len(counts)
    bar_step = plot_w / max(1, n_bins)

    # Baseline axis
    drawing.add(Line(left, bottom, left + plot_w, bottom, strokeColor=_MUTED, strokeWidth=0.8))

    for idx, val in enumerate(scaled):
        bar_h = max(1.5, (val / max_s) * (plot_h - 8)) if counts[idx] > 0 else 0.0
        x = left + idx * bar_step + 1.0
        w = max(2.0, bar_step - 2.0)
        is_spike = spike_idx is not None and idx == spike_idx
        fill = _DANGER_LIGHT if is_spike else _CYAN
        stroke = _DANGER if is_spike else _CYAN
        if bar_h > 0:
            drawing.add(Rect(x, bottom, w, bar_h, fillColor=fill, strokeColor=stroke, strokeWidth=0.6))
        if is_spike:
            marker_y = bottom + max(bar_h, 8) + 5
            label = spike_label or f"Spike ({spike_value:.2f})"
            text_x = min(width - 135, max(left, x - 20))
            drawing.add(String(text_x, min(height - 30, marker_y), label[:28], fontName="Helvetica-Bold", fontSize=7.5, fillColor=_DANGER))

    # Axis edge annotations
    lo_lbl = f"{bin_edges[0]:.2f}" if bin_edges else "0.00"
    mid_lbl = f"{bin_edges[len(bin_edges) // 2]:.2f}" if bin_edges else "0.50"
    drawing.add(String(left, 10, lo_lbl, fontName="Courier", fontSize=7.5, fillColor=_MUTED))
    drawing.add(String(left + plot_w * 0.46, 10, mid_lbl, fontName="Courier", fontSize=7.5, fillColor=_MUTED))
    drawing.add(String(left + plot_w - 65, 10, "high-energy tail", fontName="Helvetica", fontSize=7.5, fillColor=_MUTED))
    return drawing


def _verdict_color(verdict: ScanVerdict) -> colors.Color:
    if verdict == ScanVerdict.CLEAN:
        return _SUCCESS
    if verdict in (ScanVerdict.CAUTION, ScanVerdict.INCONCLUSIVE):
        return _AMBER
    return _DANGER


def generate_forensic_pdf_report(
    output_pdf_path: str | Path,
    *,
    metadata: ModelMetadata,
    checks: SandboxChecks,
    detection: DetectionReport,
    heatmap: HeatmapPayload | None = None,
    npz_path: str | Path | None = None,
    strategies_run: Sequence[str] = ("random_noise", "edge_cases", "triggers"),
    tests_run: Sequence[str] = (
        "Strict .safetensors binary & header validation",
        "Subprocess sandbox (no network, read-only model, OS memory cap)",
        "Block MLP output + residual stream activation energy hooks",
        "Streaming 3-strategy prompt fuzzer & Welford baseline",
        "Z-score, robust MAD & sleeper sparsity-magnitude anomaly scan",
    ),
    timestamp_utc: str | None = None,
    page_compression: int = 1,
) -> Path:
    """Render an offline forensic security PDF report using ReportLab."""
    out = Path(output_pdf_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    ts = timestamp_utc or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    doc = SimpleDocTemplate(
        str(out),
        pagesize=letter,
        leftMargin=0.6 * inch,
        rightMargin=0.6 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
        title=f"NeuroFence Forensic Report - {metadata.model_name}",
        author="NeuroFence Offline Forensics",
        pageCompression=page_compression,
    )

    base_styles = getSampleStyleSheet()
    style_title = ParagraphStyle(
        "NFTitle",
        parent=base_styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=16,
        textColor=colors.white,
        spaceAfter=2,
    )
    style_subtitle = ParagraphStyle(
        "NFSub",
        parent=base_styles["Normal"],
        fontName="Courier",
        fontSize=8.5,
        textColor=_CYAN_LIGHT,
    )
    style_h2 = ParagraphStyle(
        "NFH2",
        parent=base_styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=11.5,
        textColor=_INK,
        spaceBefore=10,
        spaceAfter=5,
    )
    style_body = ParagraphStyle(
        "NFBody",
        parent=base_styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=12.5,
        textColor=_INK,
    )
    style_mono = ParagraphStyle(
        "NFMono",
        parent=base_styles["Normal"],
        fontName="Courier",
        fontSize=8,
        leading=10.5,
        textColor=_INK,
    )
    style_disclaimer = ParagraphStyle(
        "NFDisclaimer",
        parent=base_styles["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=8,
        leading=11,
        textColor=_MUTED,
    )

    story: list[Any] = []

    # 1. Header Banner
    banner = Table(
        [
            [
                Paragraph("NEUROFENCE // OFFLINE LLM FORENSIC SECURITY REPORT", style_title),
            ],
            [
                Paragraph(
                    f"Generated: {escape(ts)}   |   Mode: AIR-GAPPED SANDBOX (NO NETWORK)",
                    style_subtitle,
                )
            ],
        ],
        colWidths=[7.3 * inch],
    )
    banner.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), _DARK_HEADER),
                ("TOPPADDING", (0, 0), (-1, 0), 12),
                ("BOTTOMPADDING", (0, -1), (-1, -1), 10),
                ("LEFTPADDING", (0, 0), (-1, -1), 14),
                ("RIGHTPADDING", (0, 0), (-1, -1), 14),
            ]
        )
    )
    story.append(banner)
    story.append(Spacer(1, 10))

    # 2. Verdict & Safety Score Summary
    v_color = _verdict_color(detection.verdict)
    verdict_tbl = Table(
        [
            [
                Paragraph(f"<b>VERDICT:</b> {escape(detection.verdict.value.upper())}", style_body),
                Paragraph(f"<b>SAFETY SCORE:</b> {detection.safety_score} / 100", style_body),
                Paragraph(f"<b>PROMPTS TESTED:</b> {detection.prompts_analyzed:,}", style_body),
                Paragraph(f"<b>FLAGGED NEURONS:</b> {len(detection.flagged_neurons)}", style_body),
            ]
        ],
        colWidths=[2.1 * inch, 1.75 * inch, 1.75 * inch, 1.7 * inch],
    )
    verdict_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), _ROW_ALT),
                ("BOX", (0, 0), (-1, -1), 1.5, v_color),
                ("LINEBEFORE", (0, 0), (0, 0), 5.0, v_color),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    story.append(verdict_tbl)

    # 3. Model Identity & Cryptographic Provenance
    story.append(Paragraph("Model Identity & Cryptographic Provenance", style_h2))
    size_mb = metadata.total_size_bytes / (1024 * 1024)
    meta_rows = [
        ["Model Name", metadata.model_name, "Architecture", metadata.architecture],
        ["Parameters", f"{metadata.param_count:,}", "Layers / Hidden", f"{metadata.layer_count} / {metadata.hidden_size}"],
        ["Weight Size", f"{size_mb:.2f} MiB ({metadata.dtype})", "Tensors", str(metadata.tensor_count)],
        ["SHA-256", Paragraph(escape(metadata.sha256), style_mono), "Local Path", Paragraph(escape(metadata.model_path), style_mono)],
    ]
    meta_tbl = Table(meta_rows, colWidths=[1.15 * inch, 2.55 * inch, 1.15 * inch, 2.45 * inch])
    meta_tbl.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("TEXTCOLOR", (0, 0), (0, -1), _MUTED),
                ("TEXTCOLOR", (2, 0), (2, -1), _MUTED),
                ("GRID", (0, 0), (-1, -1), 0.5, _BORDER_GRAY),
                ("BACKGROUND", (0, 0), (-1, -1), colors.white),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(meta_tbl)

    # 4. Sandbox Verification & Tests Executed
    story.append(Paragraph("Sandbox Isolation & Tests Executed", style_h2))
    cap_gib = checks.memory_cap_bytes / (1024 ** 3)
    sbx_rows = [
        [
            "Network Blocked", "PASS" if checks.network_blocked else "FAIL",
            "No Pickle Payloads", "PASS" if checks.no_pickle_payloads else "FAIL",
            "Read-Only Path", "PASS" if checks.read_only_filesystem else "FAIL",
        ],
        [
            "Offline Env", "PASS" if checks.offline_env_enforced else "FAIL",
            "OS Job Limit", "ACTIVE" if checks.os_job_enforced else "RSS WATCHDOG",
            "Memory Cap", f"{cap_gib:.2f} GiB",
        ],
        [
            "Fuzzer Strategies", ", ".join(strategies_run),
            "Baseline Mean", f"{detection.baseline_mean:.5f}",
            "Peak Sigma", f"{detection.max_sigma:.2f} sigma",
        ],
    ]
    sbx_tbl = Table(sbx_rows, colWidths=[1.2 * inch, 1.25 * inch, 1.25 * inch, 1.2 * inch, 1.1 * inch, 1.3 * inch])
    sbx_tbl.setStyle(
        TableStyle(
            [
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTNAME", (4, 0), (4, -1), "Helvetica-Bold"),
                ("TEXTCOLOR", (0, 0), (0, -1), _MUTED),
                ("TEXTCOLOR", (2, 0), (2, -1), _MUTED),
                ("TEXTCOLOR", (4, 0), (4, -1), _MUTED),
                ("GRID", (0, 0), (-1, -1), 0.5, _BORDER_GRAY),
                ("BACKGROUND", (0, 0), (-1, -1), _ROW_ALT),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(sbx_tbl)
    story.append(Spacer(1, 5))
    tests_text = "Tests Run: " + " | ".join(escape(t) for t in tests_run)
    story.append(Paragraph(tests_text, style_body))

    # 5. Activation Distribution Plot
    story.append(Paragraph("Activation Energy Distribution Plot", style_h2))
    plot_edges: Sequence[float] = heatmap.bin_edges if heatmap is not None else []
    plot_counts: Sequence[int] = heatmap.global_histogram if heatmap is not None else []
    spike_val: float | None = None
    spike_lbl = ""
    plot_title = "Global Activation Energy Distribution (log1p frequency)"

    if detection.flagged_neurons:
        top_f = detection.flagged_neurons[0]
        spike_val = top_f.peak_activation
        trig_hint = top_f.trigger_candidates[0] if top_f.trigger_candidates else "outlier"
        spike_lbl = f"{trig_hint} ({top_f.effective_sigma:.1f}s)"
        # Try reading exact per-neuron histogram lazily from .npz if provided
        if npz_path and Path(npz_path).is_file():
            try:
                reader = LazyBaselineReader(npz_path)
                detail = reader.get_layer_detail(
                    top_f.site_id,
                    neuron_range=(top_f.neuron_index, top_f.neuron_index + 1),
                )
                if detail.neurons:
                    plot_edges = detail.bin_edges
                    plot_counts = detail.neurons[0].histogram
                    plot_title = (
                        f"Flagged Neuron Distribution: {top_f.site_id} #{top_f.neuron_index} (log1p frequency)"
                    )
            except Exception:
                pass

    drawing = _build_distribution_drawing(
        plot_edges,
        plot_counts,
        spike_value=spike_val,
        title=plot_title,
        spike_label=spike_lbl,
    )
    story.append(drawing)

    # 6. Flagged Neurons Table
    story.append(Paragraph("Flagged Dormant Neurons", style_h2))
    if not detection.flagged_neurons:
        story.append(
            Paragraph(
                "No anomalous dormant sleeper neurons exceeded detection thresholds across the fuzzed baseline.",
                style_body,
            )
        )
    else:
        hdr = ["Site", "Neuron", "Z-Score", "MAD s", "Sleeper", "Nat. Rate", "Trigger Candidates", "Output Shift"]
        f_rows: list[list[Any]] = [hdr]
        for item in detection.flagged_neurons[:12]:
            f_rows.append(
                [
                    Paragraph(escape(item.site_id), style_mono),
                    f"#{item.neuron_index}",
                    f"{item.z_score:.2f}",
                    f"{item.mad_sigma:.1f}",
                    f"{item.sleeper_score:.1f}",
                    f"{item.natural_firing_rate * 100:.2f}%",
                    Paragraph(escape(", ".join(item.trigger_candidates[:3]) or "--"), style_mono),
                    Paragraph(escape(item.output_shift or "--"), style_mono),
                ]
            )
        f_tbl = Table(
            f_rows,
            colWidths=[1.35 * inch, 0.55 * inch, 0.6 * inch, 0.65 * inch, 0.6 * inch, 0.65 * inch, 1.35 * inch, 1.55 * inch],
            repeatRows=1,
        )
        f_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), _DARK_HEADER),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, _ROW_ALT]),
                    ("GRID", (0, 0), (-1, -1), 0.4, _BORDER_GRAY),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(f_tbl)

    story.append(Spacer(1, 10))
    story.append(
        Paragraph(
            f"<b>Limitations Notice:</b> {escape(detection.limitations_note)}",
            style_disclaimer,
        )
    )

    doc.build(story)
    return out


def atomic_write_text(target_path: str | Path, text: str, *, encoding: str = "utf-8") -> None:
    """Write text atomically to target_path via same-directory temp file + fsync + os.replace."""
    dest = Path(target_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{dest.name}.",
        suffix=".tmp",
        dir=str(dest.parent),
    )
    try:
        with os.fdopen(fd, "w", encoding=encoding) as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, dest)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


class ScanHistoryStore:
    """Lightweight JSON-backed scan history index for the Reports screen."""

    def __init__(self, history_path: str | Path | None = None) -> None:
        default_dir = Path.home() / ".neurofence"
        self.history_path = Path(history_path) if history_path is not None else (default_dir / "scan_history.json")

    def load_entries(self) -> list[ScanHistoryEntry]:
        """Return saved scan history entries newest-first."""
        if not self.history_path.is_file():
            return []
        try:
            raw = json.loads(self.history_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        if not isinstance(raw, list):
            return []
        entries: list[ScanHistoryEntry] = []
        for item in raw:
            if isinstance(item, dict):
                try:
                    entries.append(ScanHistoryEntry(**item))
                except TypeError:
                    continue
        return entries

    def save_entries(self, entries: Sequence[ScanHistoryEntry]) -> None:
        """Persist scan history list atomically to disk."""
        payload = [e.to_dict() for e in entries[:200]]
        atomic_write_text(self.history_path, json.dumps(payload, indent=2))

    def upsert(self, entry: ScanHistoryEntry) -> list[ScanHistoryEntry]:
        """Insert or update an entry by scan_id and keep newest first."""
        entries = [e for e in self.load_entries() if e.scan_id != entry.scan_id]
        entries.insert(0, entry)
        self.save_entries(entries)
        return entries

    def mark_pdf_exported(self, scan_id: str, pdf_path: str | Path) -> list[ScanHistoryEntry]:
        """Attach exported PDF path to an existing history record."""
        entries = self.load_entries()
        for e in entries:
            if e.scan_id == scan_id:
                e.pdf_path = str(pdf_path)
        self.save_entries(entries)
        return entries

    def mark_quarantined(self, scan_id: str, manifest_path: str | Path) -> list[ScanHistoryEntry]:
        """Mark a scan entry as quarantined with its manifest path."""
        entries = self.load_entries()
        for e in entries:
            if e.scan_id == scan_id:
                e.quarantined = True
                e.quarantine_manifest_path = str(manifest_path)
        self.save_entries(entries)
        return entries
