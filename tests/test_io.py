from __future__ import annotations

import json
import warnings

import numpy as np
import pytest

from rigcal import io, se3, sim
from rigcal.data import MOUNTS, PoseSet
from rigcal.result import Calibration

SEED = 20260812
DEG = np.pi / 180.0
EXTENSIONS = (".json", ".csv", ".npz")


def _session(mount: str, n: int = 12, seed: int = SEED) -> sim.Session:
    return sim.session(
        np.random.default_rng(seed),
        mount=mount,
        n=n,
        noise=sim.NoiseModel(cam_rot_deg=0.0, cam_trans_mm=0.0),
    )


def _poses(mount: str = "eye_in_hand", n: int = 6, metadata: bool = True) -> PoseSet:
    s = _session(mount, n)
    if not metadata:
        return PoseSet(s.poses.base_T_gripper, s.poses.cam_T_target, mount=mount)
    return PoseSet(
        s.poses.base_T_gripper,
        s.poses.cam_T_target,
        mount=mount,
        timestamps=1738000000.0 + np.arange(n) * 0.25,
        labels=[f"img_{i:03d}.png" for i in range(n)],
    )


def _write(path, doc: dict) -> None:
    path.write_text(json.dumps(doc, indent=2), encoding="utf-8")


def _doc(tmp_path, poses: PoseSet):
    path = tmp_path / "poses.json"
    io.save_poses(poses, path)
    return json.loads(path.read_text(encoding="utf-8")), path


def _strict_json(text: str):
    def refuse(token: str):
        raise AssertionError(f"bare {token} in the file: not valid JSON per RFC 8259")

    return json.loads(text, parse_constant=refuse)


def _relabel(poses: PoseSet, labels) -> PoseSet:
    return PoseSet(poses.base_T_gripper, poses.cam_T_target, mount=poses.mount, labels=labels)


def _duplicated(poses: PoseSet, delta: float) -> PoseSet:
    A = poses.base_T_gripper.copy()
    B = poses.cam_T_target.copy()
    A[4], B[4] = A[1].copy(), B[1].copy()
    A[4, 0, 3] += delta
    return PoseSet(A, B, mount=poses.mount)


def _duplicate_warnings(path) -> list:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        io.load_poses(path)
    return [w for w in caught if issubclass(w.category, io.DuplicatePoseWarning)]


def _quaternion_doc(poses: PoseSet, order: str) -> dict:
    records = []
    for i in range(len(poses)):
        record = {}
        for field in ("base_T_gripper", "cam_T_target"):
            R, t = se3.to_Rt(getattr(poses, field)[i])
            q = se3.rot_to_quat(R, scalar_first=order == "wxyz")
            record[field] = {"translation": t.tolist(), "quaternion": q.tolist()}
        records.append(record)
    return {"mount": poses.mount, "quaternion_order": order, "poses": records}


@pytest.mark.parametrize("mount", MOUNTS)
@pytest.mark.parametrize("ext", EXTENSIONS)
def test_round_trip_is_bit_exact(tmp_path, mount, ext):
    poses = _poses(mount)
    path = tmp_path / f"poses{ext}"
    io.save_poses(poses, path)
    back = io.load_poses(path)

    assert np.array_equal(back.base_T_gripper, poses.base_T_gripper)
    assert np.array_equal(back.cam_T_target, poses.cam_T_target)
    assert np.array_equal(back.timestamps, poses.timestamps)
    assert back.labels == poses.labels
    assert back.mount == mount


@pytest.mark.parametrize("ext", EXTENSIONS)
def test_round_trip_without_labels_or_timestamps(tmp_path, ext):
    poses = _poses(metadata=False)
    path = tmp_path / f"poses{ext}"
    io.save_poses(poses, path)
    back = io.load_poses(path)

    assert back.labels is None
    assert back.timestamps is None
    assert np.array_equal(back.base_T_gripper, poses.base_T_gripper)


@pytest.mark.parametrize("ext", EXTENSIONS)
def test_writing_twice_gives_the_same_file(tmp_path, ext):
    poses = _poses("eye_to_hand")
    a, b = tmp_path / f"a{ext}", tmp_path / f"b{ext}"
    io.save_poses(poses, a)
    io.save_poses(poses, b)
    if ext == ".npz":
        assert np.array_equal(io.load_poses(a).base_T_gripper, io.load_poses(b).base_T_gripper)
    else:
        assert a.read_bytes() == b.read_bytes()


@pytest.mark.parametrize("ext", (".json", ".csv"))
def test_text_files_end_with_a_newline(tmp_path, ext):
    path = tmp_path / f"poses{ext}"
    io.save_poses(_poses(), path)
    assert path.read_bytes().endswith(b"\n")
    assert not path.read_bytes().endswith(b"\n\n")
    assert b"\r" not in path.read_bytes()


def test_labels_with_commas_and_quotes_survive_csv(tmp_path):
    poses = _poses(n=3)
    poses = PoseSet(
        poses.base_T_gripper,
        poses.cam_T_target,
        mount=poses.mount,
        labels=['a,b', 'say "hi"', "plain"],
    )
    path = tmp_path / "poses.csv"
    io.save_poses(poses, path)
    assert io.load_poses(path).labels == poses.labels


@pytest.mark.parametrize("ext", EXTENSIONS)
def test_labels_that_look_like_file_syntax_survive(tmp_path, ext):
    labels = ("#0", "#retake.png", "  #indented.png", "crop[ 10, 20 ]", "roi[ -3 4 ]", "plain")
    poses = _relabel(_poses(n=6, metadata=False), labels)
    path = tmp_path / f"poses{ext}"
    io.save_poses(poses, path)
    back = io.load_poses(path)

    assert len(back) == len(poses)
    assert back.labels == labels


def test_a_label_containing_a_newline_survives_csv(tmp_path):
    poses = _relabel(_poses(n=3, metadata=False), ("a", "line1\n#line2", "c"))
    path = tmp_path / "poses.csv"
    io.save_poses(poses, path)
    assert io.load_poses(path).labels == poses.labels


@pytest.mark.parametrize("ext", EXTENSIONS)
def test_an_empty_label_is_a_label(tmp_path, ext):
    poses = _relabel(_poses(n=3, metadata=False), ("", "", ""))
    path = tmp_path / f"poses{ext}"
    io.save_poses(poses, path)
    assert io.load_poses(path).labels == ("", "", "")


def test_number_lists_stay_on_one_line(tmp_path):
    path = tmp_path / "poses.json"
    io.save_poses(_poses(n=2, metadata=False), path)
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    rows = [ln for ln in lines if ln.startswith("[") and ln.rstrip(",").endswith("]")]

    assert len(rows) == 2 * 2 * 4
    assert all(row.rstrip(",").count(",") == 3 for row in rows)


def test_a_csv_comment_banner_above_the_header_is_skipped(tmp_path):
    path = tmp_path / "poses.csv"
    io.save_poses(_poses(n=3, metadata=False), path)
    path.write_text("# written by hand\n#\n" + path.read_text("utf-8"), encoding="utf-8")
    assert len(io.load_poses(path)) == 3


@pytest.mark.parametrize("ext", EXTENSIONS)
def test_format_is_sniffed_when_the_name_says_nothing(tmp_path, ext):
    poses = _poses()
    named = tmp_path / f"poses{ext}"
    io.save_poses(poses, named)
    anonymous = tmp_path / "poses"
    anonymous.write_bytes(named.read_bytes())
    assert np.array_equal(io.load_poses(anonymous).base_T_gripper, poses.base_T_gripper)


def test_save_refuses_to_guess_the_format(tmp_path):
    with pytest.raises(ValueError, match=r"\.json, \.csv or \.npz"):
        io.save_poses(_poses(), tmp_path / "poses.yaml")


def test_load_refuses_unrecognisable_content(tmp_path):
    path = tmp_path / "poses"
    path.write_text("this is not a pose file\n", encoding="utf-8")
    with pytest.raises(ValueError, match="cannot tell what format"):
        io.load_poses(path)


def test_save_rejects_a_non_poseset(tmp_path):
    with pytest.raises(TypeError, match="takes a PoseSet"):
        io.save_poses(np.eye(4), tmp_path / "poses.json")


def test_mount_argument_fills_in_a_file_that_has_none(tmp_path):
    poses = _poses("eye_to_hand", metadata=False)
    doc, path = _doc(tmp_path, poses)
    _write(path, doc["poses"])
    with pytest.raises(ValueError, match="does not say which rig"):
        io.load_poses(path)
    assert io.load_poses(path, mount="eye_to_hand").mount == "eye_to_hand"


def test_mount_argument_must_agree_with_the_file(tmp_path):
    _, path = _doc(tmp_path, _poses("eye_in_hand"))
    assert io.load_poses(path, mount="eye_in_hand").mount == "eye_in_hand"
    with pytest.raises(ValueError, match="file says mount='eye_in_hand'"):
        io.load_poses(path, mount="eye_to_hand")


def test_unknown_mount_is_rejected(tmp_path):
    doc, path = _doc(tmp_path, _poses())
    doc["mount"] = "eye_on_stick"
    _write(path, doc)
    with pytest.raises(ValueError, match="mount is 'eye_on_stick'"):
        io.load_poses(path)
    with pytest.raises(ValueError, match="mount must be one of"):
        io.load_poses(path, mount="eye_on_stick")


def test_csv_rows_must_agree_about_the_mount(tmp_path):
    path = tmp_path / "poses.csv"
    io.save_poses(_poses(n=3), path)
    lines = path.read_text(encoding="utf-8").splitlines()
    lines[2] = lines[2].replace("eye_in_hand", "eye_to_hand")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not the same on every row"):
        io.load_poses(path)


@pytest.mark.parametrize("order", ("xyzw", "wxyz"))
def test_quaternion_records_match_the_matrix_form(tmp_path, order):
    poses = _poses()
    path = tmp_path / "quat.json"
    _write(path, _quaternion_doc(poses, order))
    back = io.load_poses(path)
    assert np.allclose(back.base_T_gripper, poses.base_T_gripper, atol=1e-12)
    assert np.allclose(back.cam_T_target, poses.cam_T_target, atol=1e-12)


def test_quaternion_order_is_required(tmp_path):
    doc = _quaternion_doc(_poses(), "xyzw")
    del doc["quaternion_order"]
    path = tmp_path / "quat.json"
    _write(path, doc)
    with pytest.raises(ValueError, match="quaternion_order"):
        io.load_poses(path)


def test_per_record_quaternion_order_is_accepted(tmp_path):
    poses = _poses()
    doc = _quaternion_doc(poses, "wxyz")
    del doc["quaternion_order"]
    for record in doc["poses"]:
        record["quaternion_order"] = "wxyz"
    path = tmp_path / "quat.json"
    _write(path, doc)
    assert np.allclose(io.load_poses(path).base_T_gripper, poses.base_T_gripper, atol=1e-12)


def test_the_two_orders_are_not_interchangeable(tmp_path):
    poses = _poses()
    doc = _quaternion_doc(poses, "xyzw")
    doc["quaternion_order"] = "wxyz"
    path = tmp_path / "quat.json"
    _write(path, doc)
    wrong = io.load_poses(path)
    rot, _ = se3.pose_error(wrong.base_T_gripper, poses.base_T_gripper)
    assert np.min(np.degrees(rot)) > 10.0
    assert np.all(np.abs(np.linalg.det(wrong.base_T_gripper[:, :3, :3]) - 1.0) < 1e-12)


def test_unknown_quaternion_order_is_rejected(tmp_path):
    doc = _quaternion_doc(_poses(), "xyzw")
    doc["quaternion_order"] = "scalar_last"
    path = tmp_path / "quat.json"
    _write(path, doc)
    with pytest.raises(ValueError, match="quaternion_order must be one of"):
        io.load_poses(path)


def test_degenerate_quaternion_is_rejected(tmp_path):
    doc = _quaternion_doc(_poses(), "xyzw")
    doc["poses"][1]["cam_T_target"]["quaternion"] = [0.0, 0.0, 0.0, 0.0]
    path = tmp_path / "quat.json"
    _write(path, doc)
    with pytest.raises(ValueError, match="no usable direction"):
        io.load_poses(path)


def test_csv_quaternion_columns_are_read(tmp_path):
    poses = _poses(n=4, metadata=False)
    header = ["mount"]
    for field in ("base_T_gripper", "cam_T_target"):
        header += [f"{field}_{k}" for k in ("qx", "qy", "qz", "qw", "tx", "ty", "tz")]
    lines = [",".join(header)]
    for i in range(len(poses)):
        row = [poses.mount]
        for field in ("base_T_gripper", "cam_T_target"):
            R, t = se3.to_Rt(getattr(poses, field)[i])
            row += [repr(float(v)) for v in se3.rot_to_quat(R)]
            row += [repr(float(v)) for v in t]
        lines.append(",".join(row))
    path = tmp_path / "poses.csv"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert np.allclose(io.load_poses(path).cam_T_target, poses.cam_T_target, atol=1e-12)


def test_non_orthonormal_rotation_names_the_row(tmp_path):
    doc, path = _doc(tmp_path, _poses())
    doc["poses"][2]["cam_T_target"][0][0] += 0.02
    _write(path, doc)
    with pytest.raises(ValueError, match=r"cam_T_target at row 2 \(img_002\.png\)"):
        io.load_poses(path)


def test_left_handed_rotation_reports_its_determinant(tmp_path):
    doc, path = _doc(tmp_path, _poses(metadata=False))
    flipped = np.asarray(doc["poses"][1]["base_T_gripper"])
    flipped[:3, 1] *= -1.0
    doc["poses"][1]["base_T_gripper"] = flipped.tolist()
    _write(path, doc)
    with pytest.raises(ValueError, match=r"det\(R\) = -1\.0"):
        io.load_poses(path)


def test_nan_names_the_row(tmp_path):
    doc, path = _doc(tmp_path, _poses())
    doc["poses"][3]["base_T_gripper"][1][3] = float("nan")
    _write(path, doc)
    with pytest.raises(ValueError, match=r"not finite in 1 shot\(s\), first at row 3"):
        io.load_poses(path)


def test_ragged_matrix_is_rejected(tmp_path):
    doc, path = _doc(tmp_path, _poses())
    doc["poses"][0]["base_T_gripper"] = [[1.0, 0.0], [0.0], [0.0, 0.0, 1.0]]
    _write(path, doc)
    with pytest.raises(ValueError, match="ragged or non-numeric"):
        io.load_poses(path)


def test_wrong_matrix_shape_is_rejected(tmp_path):
    doc, path = _doc(tmp_path, _poses())
    doc["poses"][0]["cam_T_target"] = np.eye(4)[:3].tolist()
    _write(path, doc)
    with pytest.raises(ValueError, match=r"expected a 4x4 nested list, got shape \(3, 4\)"):
        io.load_poses(path)


def test_missing_field_is_rejected(tmp_path):
    doc, path = _doc(tmp_path, _poses())
    del doc["poses"][4]["cam_T_target"]
    _write(path, doc)
    with pytest.raises(ValueError, match="record 4 has no 'cam_T_target'"):
        io.load_poses(path)


def test_pose_count_mismatch_is_rejected(tmp_path):
    poses = _poses(n=6)
    path = tmp_path / "poses.npz"
    np.savez(
        path,
        base_T_gripper=poses.base_T_gripper,
        cam_T_target=poses.cam_T_target[:4],
        mount=np.asarray(poses.mount),
    )
    with pytest.raises(ValueError, match="6 robot poses but 4 camera poses"):
        io.load_poses(path)


def test_npz_without_the_pose_arrays_is_rejected(tmp_path):
    path = tmp_path / "poses.npz"
    np.savez(path, robot=np.eye(4), camera=np.eye(4))
    with pytest.raises(ValueError, match="missing array"):
        io.load_poses(path)


def test_partly_labelled_file_is_rejected(tmp_path):
    doc, path = _doc(tmp_path, _poses())
    del doc["poses"][2]["label"]
    _write(path, doc)
    with pytest.raises(ValueError, match="5 of 6 shots have a label"):
        io.load_poses(path)


def test_partly_timestamped_file_is_rejected(tmp_path):
    doc, path = _doc(tmp_path, _poses())
    del doc["poses"][2]["timestamp"]
    _write(path, doc)
    with pytest.raises(ValueError, match="5 of 6 shots have a timestamp"):
        io.load_poses(path)


@pytest.mark.parametrize("ext", EXTENSIONS)
def test_a_non_finite_timestamp_is_refused_on_the_way_out(tmp_path, ext):
    poses = _poses()
    stamps = poses.timestamps.copy()
    stamps[2] = np.nan
    bad = PoseSet(
        poses.base_T_gripper,
        poses.cam_T_target,
        mount=poses.mount,
        timestamps=stamps,
        labels=poses.labels,
    )
    with pytest.raises(ValueError, match=r"timestamp is not finite .* row 2 \(img_002\.png\)"):
        io.save_poses(bad, tmp_path / f"poses{ext}")


def test_a_non_finite_timestamp_in_a_file_is_rejected(tmp_path):
    doc, path = _doc(tmp_path, _poses())
    doc["poses"][3]["timestamp"] = float("inf")
    _write(path, doc)
    with pytest.raises(ValueError, match=r"timestamp is not finite .* row 3 \(img_003\.png\)"):
        io.load_poses(path)


def test_json_timestamp_must_be_a_number(tmp_path):
    doc, path = _doc(tmp_path, _poses())
    doc["poses"][1]["timestamp"] = "2026-08-12T10:00:00"
    _write(path, doc)
    with pytest.raises(ValueError, match="is not a number"):
        io.load_poses(path)


def test_null_metadata_reads_as_absent(tmp_path):
    doc, path = _doc(tmp_path, _poses())
    for record in doc["poses"]:
        record["label"] = None
        record["timestamp"] = None
    _write(path, doc)
    back = io.load_poses(path)
    assert back.labels is None
    assert back.timestamps is None


def test_csv_without_pose_columns_is_rejected(tmp_path):
    path = tmp_path / "poses.csv"
    path.write_text("label,mount\na,eye_in_hand\nb,eye_in_hand\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no columns for base_T_gripper"):
        io.load_poses(path)


def test_csv_short_row_is_rejected(tmp_path):
    path = tmp_path / "poses.csv"
    io.save_poses(_poses(n=3), path)
    lines = path.read_text(encoding="utf-8").splitlines()
    lines[2] = ",".join(lines[2].split(",")[:-4])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"row 1 has no value in column"):
        io.load_poses(path)


def test_csv_non_numeric_cell_is_rejected(tmp_path):
    path = tmp_path / "poses.csv"
    io.save_poses(_poses(n=3), path)
    lines = path.read_text(encoding="utf-8").splitlines()
    cells = lines[3].split(",")
    cells[5] = "n/a"
    lines[3] = ",".join(cells)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="is not a number"):
        io.load_poses(path)


def test_csv_row_truncated_in_the_label_column_is_rejected(tmp_path):
    path = tmp_path / "poses.csv"
    io.save_poses(_poses(n=3, metadata=False), path)
    rows = [line.split(",") for line in path.read_text(encoding="utf-8").splitlines()]
    rows[0].append("label")
    for i, row in enumerate(rows[1:]):
        row.append(f"img{i}.png")
    rows[2].pop()
    path.write_text("\n".join(",".join(r) for r in rows) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"row 1 has no value in column 'label'"):
        io.load_poses(path)


def test_empty_csv_is_rejected(tmp_path):
    path = tmp_path / "poses.csv"
    path.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="no data rows"):
        io.load_poses(path)


def test_a_csv_of_nothing_but_comments_says_so(tmp_path):
    path = tmp_path / "poses.csv"
    path.write_text("# nothing here\n# really\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Every line in it is a '#' comment"):
        io.load_poses(path)


def test_a_pose_file_from_another_tool_is_refused(tmp_path):
    doc, path = _doc(tmp_path, _poses())
    doc["format"] = "somebody/else"
    _write(path, doc)
    with pytest.raises(ValueError, match="format='somebody/else'"):
        io.load_poses(path)


def test_a_newer_format_version_is_refused(tmp_path):
    doc, path = _doc(tmp_path, _poses())
    doc["version"] = io.FORMAT_VERSION + 1
    _write(path, doc)
    with pytest.raises(ValueError, match=f"format version {io.FORMAT_VERSION + 1}"):
        io.load_poses(path)

    doc["version"] = "one"
    _write(path, doc)
    with pytest.raises(ValueError, match="expected an integer format version"):
        io.load_poses(path)


def test_a_file_with_no_header_is_still_read(tmp_path):
    doc, path = _doc(tmp_path, _poses())
    del doc["format"], doc["version"]
    _write(path, doc)
    assert len(io.load_poses(path)) == 6


def test_duplicate_shots_warn_and_name_the_rows(tmp_path):
    poses = _poses(n=6)
    A = poses.base_T_gripper.copy()
    B = poses.cam_T_target.copy()
    A[4], B[4] = A[1], B[1]
    duplicated = PoseSet(A, B, mount=poses.mount, labels=poses.labels)
    path = tmp_path / "poses.json"
    io.save_poses(duplicated, path)
    with pytest.warns(io.DuplicatePoseWarning, match=r"1 \(img_001\.png\) == 4 \(img_004\.png\)"):
        io.load_poses(path)


def test_distinct_shots_do_not_warn(tmp_path, recwarn):
    path = tmp_path / "poses.json"
    io.save_poses(_poses(n=8), path)
    io.load_poses(path)
    assert [w for w in recwarn if issubclass(w.category, io.DuplicatePoseWarning)] == []


@pytest.mark.parametrize(("delta", "expected"), ((1e-11, 1), (1e-7, 0)))
def test_the_duplicate_tolerance_is_pinned_from_both_sides(tmp_path, delta, expected):
    # in between, around 4e-10, it depends on the rounding bucket
    path = tmp_path / "poses.json"
    io.save_poses(_duplicated(_poses(n=6, metadata=False), delta), path)
    assert len(_duplicate_warnings(path)) == expected


def _calibration(mount: str = "eye_in_hand") -> Calibration:
    rng = np.random.default_rng(SEED)
    return Calibration(
        X=se3.random_transform(rng, t_scale=0.1),
        Z=se3.random_transform(rng, t_scale=1.0),
        mount=mount,
        method="park+mle",
        n_shots=14,
        n_motions=91,
        cov=np.diag([1e-8, 2e-8, 3e-8, 4e-9, 5e-9, 6e-9]),
        cov_Z=np.eye(6) * 7e-9,
        cov_XZ=np.full((6, 6), 1e-11),
        inliers=np.array([True] * 12 + [False, True]),
        residuals=rng.normal(size=(14, 6)) * 1e-4,
        converged=True,
        iterations=7,
        warnings=("only 2 distinct rotation axes; t_X is weakly observable",),
        info={"cost": 1.2345e-9, "sigma_trans_m": 0.0005},
    )


@pytest.mark.parametrize("mount", MOUNTS)
def test_calibration_round_trip_is_exact(tmp_path, mount):
    cal = _calibration(mount)
    path = tmp_path / "rig.json"
    io.save_calibration(cal, path)
    back = io.load_calibration(path)

    assert np.array_equal(back.X, cal.X)
    assert np.array_equal(back.Z, cal.Z)
    assert np.array_equal(back.cov, cal.cov)
    assert np.array_equal(back.cov_Z, cal.cov_Z)
    assert np.array_equal(back.cov_XZ, cal.cov_XZ)
    assert np.array_equal(back.inliers, cal.inliers)
    assert np.array_equal(back.residuals, cal.residuals)
    assert (back.mount, back.method) == (cal.mount, cal.method)
    assert (back.n_shots, back.n_motions) == (cal.n_shots, cal.n_motions)
    assert (back.converged, back.iterations) == (cal.converged, cal.iterations)
    assert back.info == cal.info
    assert back.names() == cal.names()
    assert back.warnings == cal.warnings


def test_saving_a_distrusted_calibration_does_not_make_it_trustworthy(tmp_path):
    cal = Calibration(X=se3.identity(), mount="eye_in_hand", method="tsai").warn(
        "the rotation axes span 1 direction; t_X is unobservable along it"
    )
    path = tmp_path / "rig.json"
    io.save_calibration(cal, path)
    back = io.load_calibration(path)

    assert back.warnings == cal.warnings
    assert not back.trustworthy


def test_a_calibration_with_nothing_wrong_carries_no_warnings_key(tmp_path):
    path = tmp_path / "rig.json"
    io.save_calibration(Calibration(X=se3.identity(), mount="eye_in_hand", method="tsai"), path)
    assert "warnings" not in json.loads(path.read_text(encoding="utf-8"))
    assert io.load_calibration(path).trustworthy


def test_calibration_round_trip_with_only_x(tmp_path):
    cal = Calibration(X=se3.identity(), mount="eye_to_hand", method="tsai")
    path = tmp_path / "rig.json"
    io.save_calibration(cal, path)
    back = io.load_calibration(path)
    assert back.Z is None
    assert back.cov is None
    assert back.converged is None
    assert back.info == {}


def test_calibration_file_is_stable_and_ends_with_a_newline(tmp_path):
    cal = _calibration()
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    io.save_calibration(cal, a)
    io.save_calibration(cal, b)
    assert a.read_bytes() == b.read_bytes()
    assert a.read_bytes().endswith(b"\n")


def test_calibration_info_arrays_come_back_as_lists(tmp_path):
    cal = Calibration(
        X=se3.identity(),
        mount="eye_in_hand",
        method="mle",
        info={"robust_weights": np.ones(3), "iterations_used": np.int64(4)},
    )
    path = tmp_path / "rig.json"
    io.save_calibration(cal, path)
    info = io.load_calibration(path).info
    assert info == {"robust_weights": [1.0, 1.0, 1.0], "iterations_used": 4}


def test_calibration_strings_are_not_reformatted(tmp_path):
    cal = Calibration(
        X=se3.identity(),
        mount="eye_in_hand",
        method="park[ 1994 ]",
        info={"note": "board [ 9 x 6 ]", "cost": 1.5e-9},
    )
    path = tmp_path / "rig.json"
    io.save_calibration(cal, path)
    back = io.load_calibration(path)

    assert back.method == "park[ 1994 ]"
    assert back.info == {"note": "board [ 9 x 6 ]", "cost": 1.5e-9}


def test_a_non_finite_covariance_is_refused_rather_than_written_bare(tmp_path):
    cov = np.eye(6)
    cov[2, 2] = np.nan
    cal = Calibration(X=se3.identity(), mount="eye_in_hand", method="mle", cov=cov)
    with pytest.raises(ValueError, match="JSON has no NaN or Infinity"):
        io.save_calibration(cal, tmp_path / "rig.json")


def test_calibration_files_parse_under_a_strict_json_reader(tmp_path):
    path = tmp_path / "rig.json"
    io.save_calibration(_calibration(), path)
    poses_path = tmp_path / "poses.json"
    io.save_poses(_poses(), poses_path)

    assert _strict_json(path.read_text(encoding="utf-8"))["method"] == "park+mle"
    assert len(_strict_json(poses_path.read_text(encoding="utf-8"))["poses"]) == 6


def test_a_calibration_is_not_a_pose_set(tmp_path):
    path = tmp_path / "rig.json"
    io.save_calibration(_calibration(), path)
    with pytest.raises(ValueError, match="format='rigcal/calibration'"):
        io.load_poses(path)


def test_a_newer_calibration_version_is_refused(tmp_path):
    path = tmp_path / "rig.json"
    io.save_calibration(_calibration(), path)
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["version"] = io.FORMAT_VERSION + 1
    _write(path, doc)
    with pytest.raises(ValueError, match=f"format version {io.FORMAT_VERSION + 1}"):
        io.load_calibration(path)


def test_calibration_needs_a_json_name(tmp_path):
    with pytest.raises(ValueError, match=r"\.json"):
        io.save_calibration(_calibration(), tmp_path / "rig.npz")


def test_calibration_load_names_the_missing_field(tmp_path):
    path = tmp_path / "rig.json"
    path.write_text(json.dumps({"X": np.eye(4).tolist(), "mount": "eye_in_hand"}), "utf-8")
    with pytest.raises(ValueError, match="no 'method' field"):
        io.load_calibration(path)


def test_calibration_load_checks_shapes(tmp_path):
    path = tmp_path / "rig.json"
    path.write_text(
        json.dumps({"X": np.eye(3).tolist(), "mount": "eye_in_hand", "method": "x"}), "utf-8"
    )
    with pytest.raises(ValueError, match=r"X has shape \(3, 3\)"):
        io.load_calibration(path)


def _park_martin(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    # Park & Martin 1994 as OpenCV implements it, kept apart from rigcal.solvers on purpose
    R_A, t_A = se3.to_Rt(A)
    R_B, t_B = se3.to_Rt(B)
    a, b = se3.log_so3(R_A), se3.log_so3(R_B)
    M = b.T @ a
    w, V = np.linalg.eigh(M.T @ M)
    R_X = se3.project_so3(V @ np.diag(1.0 / np.sqrt(w)) @ V.T @ M.T)
    lhs = (np.eye(3) - R_A).reshape(-1, 3)
    rhs = (t_A - (R_X @ t_B[..., None])[..., 0]).reshape(-1)
    t_X = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
    return se3.from_Rt(R_X, t_X)


def _stack(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    assert R.ndim == 3 and R.shape[1:] == (3, 3)
    assert t.ndim == 3 and t.shape[1:] == (3, 1)
    return se3.from_Rt(R, t[..., 0])


def _pairs(n: int) -> tuple[np.ndarray, np.ndarray]:
    return np.triu_indices(n, k=1)


def _solve_handeye(arrays: dict) -> np.ndarray:
    Hg = _stack(arrays["R_gripper2base"], arrays["t_gripper2base"])
    Hc = _stack(arrays["R_target2cam"], arrays["t_target2cam"])
    i, j = _pairs(len(Hg))
    return _park_martin(se3.inverse(Hg[j]) @ Hg[i], Hc[j] @ se3.inverse(Hc[i]))


def _solve_robot_world(arrays: dict) -> tuple[np.ndarray, np.ndarray]:
    A = _stack(arrays["R_world2cam"], arrays["t_world2cam"])
    B = _stack(arrays["R_base2gripper"], arrays["t_base2gripper"])
    i, j = _pairs(len(A))
    X = _park_martin(se3.inverse(A[j]) @ A[i], se3.inverse(B[j]) @ B[i])
    return X, se3.mean(A @ X @ se3.inverse(B))


def _swap_robot_side(target: dict, source: dict, keys: tuple[str, str], take: tuple[str, str]):
    return {**target, keys[0]: source[take[0]], keys[1]: source[take[1]]}


def _error(T: np.ndarray, truth: np.ndarray) -> tuple[float, float]:
    rot, trans = se3.pose_error(T, truth)
    return float(np.degrees(rot)), float(trans)


@pytest.mark.parametrize("mount", MOUNTS)
def test_opencv_arrays_have_the_shapes_opencv_wants(mount):
    poses = _poses(mount, n=5)
    for arrays in (io.to_opencv_handeye(poses), io.to_opencv_robot_world(poses)):
        assert len(arrays) == 4
        for name, value in arrays.items():
            expected = (5, 3, 3) if name.startswith("R_") else (5, 3, 1)
            assert value.shape == expected, name
            assert value.dtype == np.float64
            assert value.flags["C_CONTIGUOUS"]


def test_opencv_arrays_do_not_alias_the_pose_set():
    poses = _poses(n=4)
    arrays = io.to_opencv_handeye(poses)
    arrays["R_gripper2base"][0, 0, 0] = 99.0
    arrays["t_target2cam"][0, 0, 0] = 99.0
    assert poses.base_T_gripper[0, 0, 0] != 99.0
    assert poses.cam_T_target[0, 0, 3] != 99.0


@pytest.mark.parametrize("mount", MOUNTS)
def test_the_two_functions_take_the_robot_pose_in_opposite_directions(mount):
    poses = _poses(mount, n=5)
    he = io.to_opencv_handeye(poses)
    rw = io.to_opencv_robot_world(poses)
    gripper2base = _stack(he["R_gripper2base"], he["t_gripper2base"])
    base2gripper = _stack(rw["R_base2gripper"], rw["t_base2gripper"])
    assert np.allclose(gripper2base, se3.inverse(base2gripper), atol=1e-14)
    assert not np.allclose(gripper2base, base2gripper, atol=1e-3)
    assert np.array_equal(he["R_target2cam"], rw["R_world2cam"])
    assert np.array_equal(he["t_target2cam"], rw["t_world2cam"])


def test_from_opencv_rejects_a_rodrigues_vector():
    with pytest.raises(ValueError, match="Rodrigues"):
        io.from_opencv_handeye(np.zeros(3), np.zeros(3), "eye_in_hand")


def test_from_opencv_rejects_a_bad_mount():
    with pytest.raises(ValueError, match="mount must be one of"):
        io.from_opencv_handeye(np.eye(3), np.zeros(3), "eye_on_stick")
    with pytest.raises(ValueError, match="mount must be one of"):
        io.from_opencv_robot_world(np.eye(3), np.zeros(3), np.eye(3), np.zeros(3), None)


def test_from_opencv_rejects_a_non_rotation():
    with pytest.raises(ValueError, match="not valid rigid transforms"):
        io.from_opencv_handeye(np.eye(3) * 1.01, np.zeros(3), "eye_in_hand")


def test_to_opencv_rejects_a_non_poseset():
    with pytest.raises(TypeError, match="takes a PoseSet"):
        io.to_opencv_handeye({"base_T_gripper": np.eye(4)})


@pytest.mark.parametrize("mount", MOUNTS)
def test_handeye_arrays_satisfy_opencvs_equation(mount):
    s = _session(mount)
    arrays = io.to_opencv_handeye(s.poses)
    Hg = _stack(arrays["R_gripper2base"], arrays["t_gripper2base"])
    Hc = _stack(arrays["R_target2cam"], arrays["t_target2cam"])
    i, j = _pairs(len(Hg))
    A = se3.inverse(Hg[j]) @ Hg[i]
    B = Hc[j] @ se3.inverse(Hc[i])
    truth = s.rig.X if mount == "eye_in_hand" else s.rig.Z
    assert np.max(np.abs(A @ truth - truth @ B)) < 1e-12


@pytest.mark.parametrize("mount", MOUNTS)
def test_robot_world_arrays_satisfy_opencvs_equation(mount):
    s = _session(mount)
    arrays = io.to_opencv_robot_world(s.poses)
    A = _stack(arrays["R_world2cam"], arrays["t_world2cam"])
    B = _stack(arrays["R_base2gripper"], arrays["t_base2gripper"])
    if s.rig.mount == "eye_in_hand":
        base2world, gripper2cam = se3.inverse(s.rig.Z), se3.inverse(s.rig.X)
    else:
        base2world, gripper2cam = se3.inverse(s.rig.X), se3.inverse(s.rig.Z)
    assert np.max(np.abs(A @ base2world - gripper2cam @ B)) < 1e-12

    X, Z = io.from_opencv_robot_world(
        base2world[:3, :3], base2world[:3, 3], gripper2cam[:3, :3], gripper2cam[:3, 3], mount
    )
    assert np.allclose(X, s.rig.X, atol=1e-14)
    assert np.allclose(Z, s.rig.Z, atol=1e-14)


@pytest.mark.parametrize("mount", MOUNTS)
def test_handeye_recovers_the_true_rig(mount):
    s = _session(mount)
    solved = _solve_handeye(io.to_opencv_handeye(s.poses))
    got = io.from_opencv_handeye(solved[:3, :3], solved[:3, 3:4], mount)
    truth = s.rig.X if mount == "eye_in_hand" else s.rig.Z
    rot, trans = _error(got, truth)
    assert rot < 1e-9
    assert trans < 1e-12


@pytest.mark.parametrize("mount", MOUNTS)
def test_robot_world_recovers_the_true_rig(mount):
    s = _session(mount)
    base2world, gripper2cam = _solve_robot_world(io.to_opencv_robot_world(s.poses))
    X, Z = io.from_opencv_robot_world(
        base2world[:3, :3], base2world[:3, 3], gripper2cam[:3, :3], gripper2cam[:3, 3], mount
    )
    for got, truth in ((X, s.rig.X), (Z, s.rig.Z)):
        rot, trans = _error(got, truth)
        assert rot < 1e-9
        assert trans < 1e-12


@pytest.mark.parametrize("mount", MOUNTS)
def test_handeye_with_the_robot_pose_inverted_is_badly_wrong(mount):
    s = _session(mount)
    mixed = _swap_robot_side(
        io.to_opencv_handeye(s.poses),
        io.to_opencv_robot_world(s.poses),
        ("R_gripper2base", "t_gripper2base"),
        ("R_base2gripper", "t_base2gripper"),
    )
    solved = _solve_handeye(mixed)
    truth = s.rig.X if mount == "eye_in_hand" else s.rig.Z
    rot, trans = _error(io.from_opencv_handeye(solved[:3, :3], solved[:3, 3], mount), truth)
    assert rot > 30.0
    assert trans > 0.1


@pytest.mark.parametrize("mount", MOUNTS)
def test_robot_world_with_the_robot_pose_inverted_is_badly_wrong(mount):
    s = _session(mount)
    mixed = _swap_robot_side(
        io.to_opencv_robot_world(s.poses),
        io.to_opencv_handeye(s.poses),
        ("R_base2gripper", "t_base2gripper"),
        ("R_gripper2base", "t_gripper2base"),
    )
    base2world, gripper2cam = _solve_robot_world(mixed)
    X, Z = io.from_opencv_robot_world(
        base2world[:3, :3], base2world[:3, 3], gripper2cam[:3, :3], gripper2cam[:3, 3], mount
    )
    for got, truth in ((X, s.rig.X), (Z, s.rig.Z)):
        rot, trans = _error(got, truth)
        assert rot > 30.0
        assert trans > 0.1


@pytest.mark.parametrize("mount", MOUNTS)
def test_the_mount_argument_changes_what_the_output_means(mount):
    s = _session(mount)
    solved = _solve_handeye(io.to_opencv_handeye(s.poses))
    right = io.from_opencv_handeye(solved[:3, :3], solved[:3, 3], mount)
    other = "eye_to_hand" if mount == "eye_in_hand" else "eye_in_hand"
    base2world, gripper2cam = _solve_robot_world(io.to_opencv_robot_world(s.poses))
    X_right, _ = io.from_opencv_robot_world(
        base2world[:3, :3], base2world[:3, 3], gripper2cam[:3, :3], gripper2cam[:3, 3], mount
    )
    X_other, _ = io.from_opencv_robot_world(
        base2world[:3, :3], base2world[:3, 3], gripper2cam[:3, :3], gripper2cam[:3, 3], other
    )
    assert np.allclose(right, s.rig.X if mount == "eye_in_hand" else s.rig.Z, atol=1e-9)
    assert not np.allclose(X_right, X_other, atol=1e-3)


@pytest.mark.parametrize("mount", MOUNTS)
def test_a_saved_session_still_calibrates(tmp_path, mount):
    s = _session(mount)
    path = tmp_path / "session.csv"
    io.save_poses(s.poses, path)
    solved = _solve_handeye(io.to_opencv_handeye(io.load_poses(path)))
    got = io.from_opencv_handeye(solved[:3, :3], solved[:3, 3], mount)
    rot, trans = _error(got, s.rig.X if mount == "eye_in_hand" else s.rig.Z)
    assert rot < 1e-9
    assert trans < 1e-12
