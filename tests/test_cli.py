from __future__ import annotations

import json
import re

import numpy as np
import pytest

from rigcal import diagnostics, io, se3, sim
from rigcal.cli import main
from rigcal.solvers import list_methods

SEED = 20260812
DEG = np.pi / 180.0

# solver lands within 0.3 mm at the demo defaults
TRANS_TOL_MM = 2.0
ROT_TOL_DEG = 0.2

_BRACKETED = re.compile(r"\[([^\]]+)\]")


def _run(capsys, *argv: str) -> tuple[int, str, str]:
    code = main(list(argv))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def _demo(capsys, tmp_path, scenario: str = "orbit", shots: int = 20, seed: int = 0):
    out = tmp_path / scenario
    code, text, _ = _run(
        capsys,
        "demo",
        "--out",
        str(out),
        "--scenario",
        scenario,
        "--shots",
        str(shots),
        "--seed",
        str(seed),
    )
    assert code == 0
    return out, out / "poses.json", text


def _numbers(body: str) -> np.ndarray:
    return np.array([float(v) for v in body.replace(",", " ").split()])


def _translation(text: str, name: str) -> np.ndarray:
    match = re.search(rf"{name}\s+t = \[([^\]]+)\]", text)
    assert match is not None, f"no {name} translation in:\n{text}"
    return _numbers(match.group(1))


def _rotation_deg(text: str, name: str) -> float:
    match = re.search(rf"{name}\s+t = \[[^\]]+\] m\s+rot = ([-\d.]+) deg", text)
    assert match is not None, f"no {name} rotation in:\n{text}"
    return float(match.group(1))


def _unit_vectors(text: str) -> list[np.ndarray]:
    out = []
    for body in _BRACKETED.findall(text):
        try:
            v = _numbers(body)
        except ValueError:
            continue
        if v.shape == (3,) and abs(float(np.linalg.norm(v)) - 1.0) < 0.01:
            out.append(v)
    return out


def _separation_deg(u: np.ndarray, v: np.ndarray) -> float:
    return float(np.degrees(np.arccos(min(1.0, abs(float(u @ v))))))


def test_demo_writes_a_session_the_other_commands_can_read(capsys, tmp_path):
    _, poses, text = _demo(capsys, tmp_path)

    assert poses.exists()
    assert len(io.load_poses(poses)) == 20
    assert str(poses) in text
    assert "gripper_T_cam" in text and "base_T_target" in text


def test_solve_recovers_the_ground_truth_demo_printed(capsys, tmp_path):
    _, poses, printed = _demo(capsys, tmp_path)
    code, solved, _ = _run(capsys, "solve", str(poses))

    assert code == 0
    truth = _translation(printed, "gripper_T_cam")
    answer = _translation(solved, "gripper_T_cam")
    assert np.max(np.abs(answer - truth)) * 1e3 < TRANS_TOL_MM
    assert abs(_rotation_deg(solved, "gripper_T_cam") - _rotation_deg(printed, "gripper_T_cam")) < (
        ROT_TOL_DEG
    )


def test_solve_recovers_the_rig_demo_simulated(capsys, tmp_path):
    _, poses, _ = _demo(capsys, tmp_path)
    saved = tmp_path / "cal.json"
    code, _, _ = _run(capsys, "solve", str(poses), "-o", str(saved))
    assert code == 0

    rig = sim.session(np.random.default_rng(0), n=20, views="orbit").rig
    cal = io.load_calibration(saved)
    rot, trans = se3.pose_error(cal.X, rig.X)
    assert np.degrees(rot) < ROT_TOL_DEG
    assert trans * 1e3 < TRANS_TOL_MM
    assert cal.cov is not None


def test_check_passes_a_well_posed_session(capsys, tmp_path):
    _, poses, _ = _demo(capsys, tmp_path)
    code, text, _ = _run(capsys, "check", str(poses))

    assert code == 0
    assert "safe to solve" in text
    assert "rank 6 of 6" in text


def test_check_fails_a_turntable_and_names_the_direction_it_loses(capsys, tmp_path):
    _, poses, _ = _demo(capsys, tmp_path, "turntable", shots=12)
    code, text, _ = _run(capsys, "check", str(poses))

    assert code == 1
    assert "NOT safe to solve" in text

    degenerate = diagnostics.observability(io.load_poses(poses).motions("all")).shared_axis
    named = [v for v in _unit_vectors(text) if _separation_deg(v, degenerate) < 1.0]
    assert named, f"the report never names the shared rotation axis {degenerate}:\n{text}"


def test_check_fails_a_gantry_that_never_rotates(capsys, tmp_path):
    # rank 3 in exact arithmetic, the camera noise fills in the rest
    _, poses, _ = _demo(capsys, tmp_path, "translation_only", shots=12)
    code, text, _ = _run(capsys, "check", str(poses))

    assert code == 1
    assert "rank 6 of 6" in text
    assert "no_rotation" in text


@pytest.mark.parametrize("pairing", ("all", "consecutive", "chain"))
def test_check_accepts_every_pairing(capsys, tmp_path, pairing):
    _, poses, _ = _demo(capsys, tmp_path, shots=8)
    code, text, _ = _run(capsys, "check", str(poses), "--pairing", pairing)

    assert code == 0
    assert f"({pairing} pairing)" in text


def test_check_holds_the_shots_against_the_noise_it_is_given(capsys, tmp_path):
    noise = sim.NoiseModel(cam_rot_deg=0.3, cam_trans_mm=3.0)
    path = tmp_path / "noisy.json"
    io.save_poses(sim.session(np.random.default_rng(0), n=20, noise=noise).poses, path)

    code, text, _ = _run(capsys, "check", str(path))
    assert code == 1 and "screw_incongruent" in text

    code, text, _ = _run(capsys, "check", str(path), "--cam-rot-deg", "0.3", "--cam-trans-mm", "3")
    assert code == 0 and "screw_incongruent" not in text


def test_solve_exits_zero_when_the_answer_is_clean(capsys, tmp_path):
    _, poses, _ = _demo(capsys, tmp_path)
    code, text, err = _run(capsys, "solve", str(poses))

    assert code == 0
    assert "WARNING" not in text
    assert err == ""
    assert "1-sigma" in text


def test_solve_exits_one_when_the_answer_carries_warnings(capsys, tmp_path):
    _, poses, _ = _demo(capsys, tmp_path, "turntable", shots=12)
    code, text, _ = _run(capsys, "solve", str(poses), "--method", "daniilidis")

    assert code == 1
    assert "WARNING" in text
    assert "rank deficient" in text


def test_solve_reports_a_solver_that_refuses_rather_than_a_traceback(capsys, tmp_path):
    _, poses, _ = _demo(capsys, tmp_path, "turntable", shots=12)
    code, text, err = _run(capsys, "solve", str(poses))

    assert code == 1
    assert err == ""
    assert "Not solving: shah" in text
    assert "rigcal plan" in text


def test_solve_json_round_trips(capsys, tmp_path):
    _, poses, _ = _demo(capsys, tmp_path)
    code, text, _ = _run(capsys, "solve", str(poses), "--json")

    assert code == 0
    doc = json.loads(text)
    assert doc["mount"] == "eye_in_hand"
    assert doc["X_name"] == "gripper_T_cam"
    assert np.asarray(doc["X"]).shape == (4, 4)
    assert np.asarray(doc["cov"]).shape == (6, 6)
    assert doc["n_shots"] == 20


def test_solve_json_carries_the_warnings_too(capsys, tmp_path):
    _, poses, _ = _demo(capsys, tmp_path, "turntable", shots=12)
    code, text, _ = _run(capsys, "solve", str(poses), "--method", "daniilidis", "--json")

    assert code == 1
    doc = json.loads(text)
    assert doc["warnings"]
    assert "cov" not in doc


def test_solve_writes_the_calibration_it_printed(capsys, tmp_path):
    _, poses, _ = _demo(capsys, tmp_path)
    saved = tmp_path / "cal.json"
    code, text, _ = _run(capsys, "solve", str(poses), "-o", str(saved))

    assert code == 0
    assert str(saved) in text
    cal = io.load_calibration(saved)
    assert np.allclose(_translation(text, "gripper_T_cam"), cal.X[:3, 3], atol=1e-5)


@pytest.mark.parametrize("method", list_methods())
def test_solve_accepts_every_registered_method(capsys, tmp_path, method):
    _, poses, _ = _demo(capsys, tmp_path, shots=10)
    code, text, _ = _run(capsys, "solve", str(poses), "--method", method)

    assert code == 0
    assert method in text.splitlines()[0]


def test_solve_refuses_a_noise_model_of_all_zeros(capsys, tmp_path):
    _, poses, _ = _demo(capsys, tmp_path, shots=8)
    code, text, err = _run(
        capsys, "solve", str(poses), "--cam-rot-deg", "0", "--cam-trans-mm", "0"
    )

    assert code == 2
    assert text == ""
    assert "--cam-rot-deg" in err


def test_solve_refuses_negative_noise(capsys, tmp_path):
    _, poses, _ = _demo(capsys, tmp_path, shots=8)
    code, _, err = _run(capsys, "solve", str(poses), "--cam-trans-mm", "-1")

    assert code == 2
    assert "cam_trans_mm" in err


def test_a_mount_that_disagrees_with_the_file_is_an_error(capsys, tmp_path):
    _, poses, _ = _demo(capsys, tmp_path, shots=8)
    code, _, err = _run(capsys, "solve", str(poses), "--mount", "eye_to_hand")

    assert code == 2
    assert "eye_to_hand" in err and "Traceback" not in err


def test_plan_breaks_the_turntable_degeneracy(capsys, tmp_path):
    _, poses, _ = _demo(capsys, tmp_path, "turntable", shots=12)
    code, text, _ = _run(capsys, "plan", str(poses), "-k", "3")

    assert code == 0
    degenerate = diagnostics.observability(io.load_poses(poses).motions("all")).shared_axis
    moves = re.findall(r"move\s+([\d.]+) deg about \[([^\]]+)\]", text)
    assert len(moves) == 3

    angle, axis = moves[0]
    assert _separation_deg(_numbers(axis), degenerate) > 45.0
    assert float(angle) > 30.0

    now, predicted = (float(v) for v in re.findall(r"condition ([\d.e+]+)", text))
    assert predicted < now / 10.0


def test_plan_gains_are_positive_and_decreasing(capsys, tmp_path):
    _, poses, _ = _demo(capsys, tmp_path, "turntable", shots=12)
    code, text, _ = _run(capsys, "plan", str(poses), "-k", "4")

    assert code == 0
    gains = [float(g) for g in re.findall(r"gain\s+([-+\d.]+) nats", text)]
    assert len(gains) == 4
    assert all(g > 0 for g in gains)
    assert gains == sorted(gains, reverse=True)


def test_plan_never_suggests_the_same_view_twice(capsys, tmp_path):
    _, poses, _ = _demo(capsys, tmp_path, "turntable", shots=12)
    code, text, _ = _run(capsys, "plan", str(poses), "-k", "5", "--pool", "40")

    assert code == 0
    views = re.findall(r"view\s+t = \[([^\]]+)\]", text)
    assert len(views) == 5
    assert len(set(views)) == 5


def test_plan_gains_stay_finite_on_an_exactly_degenerate_session(capsys, tmp_path):
    # with an absolute prior of 1e-9 the gain came out +inf at 0.05 mm
    exact = sim.session(
        np.random.default_rng(0),
        n=12,
        views="turntable",
        noise=sim.NoiseModel(cam_rot_deg=0.0, cam_trans_mm=0.0),
    )
    poses = tmp_path / "exact.json"
    io.save_poses(exact.poses, poses)

    code, text, _ = _run(capsys, "plan", str(poses), "-k", "3", "--cam-trans-mm", "0.05")

    assert code == 0
    gains = [float(g) for g in re.findall(r"gain\s+([-+\d.]+) nats", text)]
    assert len(gains) == 3
    assert all(np.isfinite(g) and g > 0 for g in gains)
    assert "rank 5 of 6" in text
    assert "[restores a direction the shots cannot see]" in text


def test_plan_only_flags_a_gain_the_prior_is_holding_up(capsys, tmp_path):
    _, poses, _ = _demo(capsys, tmp_path, "turntable", shots=12)
    code, text, _ = _run(capsys, "plan", str(poses), "-k", "2", "--criterion", "a")

    assert code == 0
    assert "restores a direction" not in text


@pytest.mark.parametrize("criterion", ("d", "a", "e"))
def test_plan_runs_every_criterion(capsys, tmp_path, criterion):
    _, poses, _ = _demo(capsys, tmp_path, shots=8)
    code, text, _ = _run(capsys, "plan", str(poses), "-k", "2", "--criterion", criterion)

    assert code == 0
    assert f"{criterion}-optimality" in text


def test_plan_is_deterministic_in_its_seed(capsys, tmp_path):
    _, poses, _ = _demo(capsys, tmp_path, shots=8)
    _, first, _ = _run(capsys, "plan", str(poses), "-k", "3", "--seed", "7")
    _, again, _ = _run(capsys, "plan", str(poses), "-k", "3", "--seed", "7")
    _, other, _ = _run(capsys, "plan", str(poses), "-k", "3", "--seed", "8")

    assert first == again
    assert first != other


def test_plan_rejects_more_views_than_the_pool_holds(capsys, tmp_path):
    _, poses, _ = _demo(capsys, tmp_path, shots=8)
    code, _, err = _run(capsys, "plan", str(poses), "-k", "10", "--pool", "5")

    assert code == 2
    assert "-k" in err and "Traceback" not in err


def test_convert_round_trips_through_every_format(capsys, tmp_path):
    _, poses, _ = _demo(capsys, tmp_path, shots=6)
    csv, npz, back = tmp_path / "a.csv", tmp_path / "b.npz", tmp_path / "c.json"

    for source, dest in ((poses, csv), (csv, npz), (npz, back)):
        code, text, _ = _run(capsys, "convert", str(source), str(dest))
        assert code == 0
        assert str(dest) in text

    first, last = io.load_poses(poses), io.load_poses(back)
    assert np.array_equal(first.base_T_gripper, last.base_T_gripper)
    assert np.array_equal(first.cam_T_target, last.cam_T_target)
    assert first.mount == last.mount
    assert first.labels == last.labels


def test_convert_refuses_a_format_it_cannot_name(capsys, tmp_path):
    _, poses, _ = _demo(capsys, tmp_path, shots=6)
    code, _, err = _run(capsys, "convert", str(poses), str(tmp_path / "out.yaml"))

    assert code == 2
    assert "Traceback" not in err


def test_methods_lists_every_registered_solver(capsys):
    code, text, _ = _run(capsys, "methods")

    assert code == 0
    for name in list_methods():
        assert re.search(rf"^\s+{name}(\s|$)", text, re.MULTILINE), f"{name} is not listed"


@pytest.mark.parametrize(
    "argv",
    (
        [],
        ["solve"],
        ["nosuchcommand"],
        ["solve", "missing.json"],
        ["solve", "missing.json", "--method", "nosuchsolver"],
        ["check", "missing.json", "--pairing", "sideways"],
        ["demo", "--scenario", "nosuchscenario"],
        ["plan", "missing.json", "--criterion", "z"],
    ),
)
def test_bad_usage_exits_two_with_a_message_and_no_traceback(capsys, argv):
    code, text, err = _run(capsys, *argv)

    assert code == 2
    assert text == ""
    assert err.strip()
    assert "Traceback" not in err


@pytest.mark.parametrize("where", ("before", "after"))
def test_traceback_flag_lets_the_exception_out(capsys, where):
    argv = (
        ["--traceback", "solve", "missing.json"]
        if where == "before"
        else ["solve", "missing.json", "--traceback"]
    )
    with pytest.raises(FileNotFoundError):
        main(argv)


@pytest.mark.parametrize(
    "argv", ([], ["solve"], ["check"], ["plan"], ["demo"], ["convert"], ["methods"])
)
def test_help_is_available_everywhere(capsys, argv):
    code, text, _ = _run(capsys, *argv, "--help")

    assert code == 0
    assert text.startswith("usage: rigcal")


def test_the_top_level_help_documents_the_exit_codes(capsys):
    code, text, _ = _run(capsys, "--help")

    assert code == 0
    assert "exit codes" in text
    for status in ("0", "1", "2"):
        assert re.search(rf"^\s+{status}\s", text, re.MULTILINE)
