"""Tests for Phase 9 (Showdown Table & Final Report)."""

from __future__ import annotations

import json

from src.config import FIGURES_DIR, RESULTS_DIR


def test_phase9_outputs():
    showdown_path = RESULTS_DIR / "phase9_showdown.json"
    report_path = RESULTS_DIR / "phase9_report.md"
    fig_path = FIGURES_DIR / "phase9_master_showdown.png"

    assert showdown_path.exists()
    assert report_path.exists()
    assert fig_path.exists()

    data = json.loads(showdown_path.read_text(encoding="utf-8"))
    assert abs(data["locked_threshold_accuracy"] - 0.64929) < 1e-6
    assert len(data["showdown_table"]) == 12
