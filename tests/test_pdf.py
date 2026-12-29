"""Check PDF links and extracted numbers, including four-digit denominators."""

import shutil
import subprocess

import pytest

from occam_rl import reporting


def test_pdf_links_exclude_sentence_punctuation(tmp_path, monkeypatch):
    monkeypatch.setattr(reporting, "ROOT", tmp_path)
    reporting.build_pdf("# Sources\nSee (https://example.org/card).\nhttps://example.org/A_(B)\n", [])
    pdf = (tmp_path / "output/pdf/paper.pdf").read_bytes()
    assert b"/URI (https://example.org/card)" in pdf
    assert b"/URI (https://example.org/A_\\(B\\))" in pdf


@pytest.mark.skipif(not shutil.which("pdftotext"), reason="Poppler is needed to read rendered text")
def test_paired_counts_stay_intact_in_the_printed_paper(tmp_path, monkeypatch):
    """Keep long sampled counts legible in all views, including the eight-term follow-up."""
    monkeypatch.setattr(reporting, "ROOT", tmp_path)
    reporting.build_pdf("""# Example
| Policy | Train min | Four | Six | Four, sampled | Eight | Eight, equations |
| Occam | 1 | 200/256 | 61/64 | 1999/2048 | 456/512 | 455/512 |

| Policy | Strict | Accuracy | 95% batch | With steps | Submitted | Last integer | Mean tokens |
| Example | 1999/2048 | 97.6% | 97% to 98% | 1998/2048 | 2000/2048 | 1999/2048 | 51 |

| Occam seed | Comparator | Same text | Wins | Wrong | Missing | Loose | Losses | Wrong | Missing | Loose |
| 17 | Example | 1111/2048 | 25 | 23 | 2 | 0 | 30 | 22 | 8 | 3 |

| Policy | Equations | Tagged answer | Both |
| Example | 455/512 · 88.9% (86.0% to 91.3%) | 456/512 | 455/512 |
""", [])
    pdf = tmp_path / "output/pdf/paper.pdf"
    text = subprocess.check_output(["pdftotext", "-layout", str(pdf), "-"], text=True)
    assert text.count("/2048") == 6 and text.count("/512") == 5


def test_paper_keeps_named_evidence_links_in_table_cells(tmp_path, monkeypatch):
    monkeypatch.setattr(reporting, "ROOT", tmp_path)
    reporting.build_pdf("| Run | Result |\n| [Evidence](https://example.org/log) | Pending |\n", [])
    assert b"/URI (https://example.org/log)" in (tmp_path / "output/pdf/paper.pdf").read_bytes()


@pytest.mark.skipif(not shutil.which("pdftotext"), reason="Poppler is needed to read rendered text")
def test_paper_prints_literal_answer_tags_without_markdown(tmp_path, monkeypatch):
    """Keep the original tags and visually separate synthetic examples from observations."""
    monkeypatch.setattr(reporting, "ROOT", tmp_path)
    reporting.build_pdf("**Synthetic example.** `<answer>-66</answer>`\n## AI statement\n`src/path.py`", [])
    pdf = tmp_path / "output/pdf/paper.pdf"
    text = subprocess.check_output(["pdftotext", str(pdf), "-"], text=True)
    assert "Synthetic example." in text and "<answer>-66</answer>" in text and "src/path.py" in text
    assert "**" not in text and "`" not in text
