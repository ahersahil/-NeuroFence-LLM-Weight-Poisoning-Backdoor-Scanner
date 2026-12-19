"""Screen 4: Forensic scan history and PDF report export/open screen."""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import QUrl, pyqtSignal
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (
    QFileDialog,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.widgets.cards import ForensicCard, StatusPill
from backend.models import ScanHistoryEntry
from backend.report.pdf_report import ScanHistoryStore


class ReportsView(QWidget):
    """Displays persistent scan history with hash, date, safety score, and Open/Export PDF actions."""

    export_current_requested = pyqtSignal()

    def __init__(self, history_store: ScanHistoryStore | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.history_store = history_store or ScanHistoryStore()
        self._entries: list[ScanHistoryEntry] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 18)
        root.setSpacing(14)

        card = ForensicCard("Forensic Scan History & PDF Reports")
        assert card.header_layout is not None

        self.export_btn = QPushButton("Export Current PDF Report")
        self.export_btn.setObjectName("PrimaryButton")
        self.export_btn.setEnabled(False)
        self.export_btn.clicked.connect(self.export_current_requested.emit)

        refresh_btn = QPushButton("Refresh")
        refresh_btn.setObjectName("SecondaryButton")
        refresh_btn.clicked.connect(self.refresh)

        self.count_pill = StatusPill("0 SCANS", tone="cyan")

        card.header_layout.addWidget(self.export_btn)
        card.header_layout.addSpacing(8)
        card.header_layout.addWidget(refresh_btn)
        card.header_layout.addSpacing(8)
        card.header_layout.addWidget(self.count_pill)

        desc = QLabel(
            "Offline archive of completed scans. Exported PDFs include model SHA-256, sandbox checks, "
            "prompt counts, flagged neurons, and activation distribution plots."
        )
        desc.setObjectName("MutedLabel")
        desc.setWordWrap(True)
        card.root_layout.addWidget(desc)

        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(
            ["Model", "SHA-256", "Date (UTC)", "Score", "Verdict", "Status", "PDF Action"]
        )
        self.table.setAlternatingRowColors(True)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        header = self.table.horizontalHeader()
        assert header is not None
        for idx in range(6):
            header.setSectionResizeMode(idx, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(6, QHeaderView.ResizeMode.ResizeToContents)
        card.root_layout.addWidget(self.table, 1)

        root.addWidget(card, 1)
        self.refresh()

    def set_current_export_ready(self, ready: bool) -> None:
        """Enable or disable the top Export Current PDF button."""
        self.export_btn.setEnabled(ready)

    def refresh(self) -> None:
        """Reload scan history entries from disk and populate the table."""
        self._entries = self.history_store.load_entries()
        self.count_pill.setText(f"{len(self._entries)} SCANS")
        self.table.setRowCount(len(self._entries))

        for row_idx, entry in enumerate(self._entries):
            self.table.setItem(row_idx, 0, QTableWidgetItem(entry.model_name))
            self.table.setItem(row_idx, 1, QTableWidgetItem(entry.sha256[:16] + "..."))
            self.table.setItem(row_idx, 2, QTableWidgetItem(entry.timestamp_utc))
            self.table.setItem(row_idx, 3, QTableWidgetItem(f"{entry.safety_score}/100"))
            self.table.setItem(row_idx, 4, QTableWidgetItem(entry.verdict))

            status_txt = "MARKED READ-ONLY" if entry.quarantined else ("PDF READY" if entry.pdf_path else "SCANNED")
            self.table.setItem(row_idx, 5, QTableWidgetItem(status_txt))

            action_btn = QPushButton("Open PDF" if entry.pdf_path else "Locate PDF")
            action_btn.setObjectName("SecondaryButton")
            action_btn.clicked.connect(lambda _c=False, e=entry: self._open_entry_pdf(e))
            self.table.setCellWidget(row_idx, 6, action_btn)

    def _open_entry_pdf(self, entry: ScanHistoryEntry) -> None:
        pdf = Path(entry.pdf_path) if entry.pdf_path else None
        if pdf is not None and pdf.is_file():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(pdf.resolve())))
            return

        chosen, _ = QFileDialog.getOpenFileName(
            self,
            f"Locate PDF Report for {entry.model_name}",
            str(Path.cwd()),
            "PDF Files (*.pdf)",
        )
        if chosen:
            self.history_store.mark_pdf_exported(entry.scan_id, chosen)
            self.refresh()
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(chosen).resolve())))
        else:
            QMessageBox.information(
                self,
                "No PDF Exported Yet",
                "Use 'Export PDF Report' on Scan Results or above to generate the PDF for this scan.",
            )
