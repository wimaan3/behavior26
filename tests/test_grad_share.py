"""analysis/grad_share.py on synthetic trainer logs in the real line formats."""

from __future__ import annotations

import pytest

from analysis import grad_share as gs


def _log(progress_loss0: float, g_prog: float, share: float, steps: int = 11) -> str:
    lines = ["1790918028.68 term_grad_norms   True"]
    for s in range(steps):
        pl = progress_loss0 if s == 0 else progress_loss0 * 0.99
        lines.append(f"1790918319.85 Step {s}: action_loss=0.0800, grad_norm=1.2, loss=0.09, "
                     f"param_norm=1801.9, progress_loss={pl:.4f}")
        if s % 5 == 0:
            lines.append(f"Step {s}: grad_norm_action=1.000000, grad_norm_progress_raw={g_prog:.6f}, "
                         f"grad_norm_progress={0.15 * g_prog:.6f}, progress_grad_share={share:.6f}, "
                         f"grad_cosine_action_progress=0.010000")
    return "\n".join(lines)


def test_parse_separates_training_and_gradient_lines():
    train, grads = gs.parse(_log(0.58, 1.6, 0.19))
    assert len(train) == 11 and len(grads) == 3
    assert grads[5]["grad_norm_progress_raw"] == pytest.approx(1.6)
    assert train[0]["progress_loss"] == pytest.approx(0.58)


def test_vanishing_gradient_shows_as_small_ratio_and_valid():
    start = gs.summarise(_log(0.58, 1.6, 0.19))
    end = gs.summarise(_log(0.023, 0.08, 0.012))
    cmp = gs.compare(start, end)
    assert cmp["valid"]
    assert cmp["ratio_grad_norm_progress_raw"] == pytest.approx(0.05)
    assert cmp["ratio_progress_grad_share"] == pytest.approx(0.012 / 0.19)


def test_unloaded_head_on_the_end_checkpoint_voids_the_comparison():
    start = gs.summarise(_log(0.58, 1.6, 0.19))
    end = gs.summarise(_log(0.60, 1.5, 0.18))   # head looks freshly initialised
    cmp = gs.compare(start, end)
    assert not cmp["valid"]
    assert cmp["checks"][0].startswith("FAIL")


def test_log_without_gradient_lines_is_an_error():
    with pytest.raises(ValueError):
        gs.summarise("Step 0: action_loss=0.08, progress_loss=0.5")


def test_cli_exit_code_and_json(tmp_path):
    a, b, j = tmp_path / "s.log", tmp_path / "e.log", tmp_path / "o.json"
    a.write_text(_log(0.58, 1.6, 0.19))
    b.write_text(_log(0.023, 0.08, 0.012))
    assert gs.main([str(a), str(b), "--json", str(j)]) == 0
    assert '"valid": true' in j.read_text()
