from __future__ import annotations

import csv
import json
import math
import warnings
from pathlib import Path
from typing import Any

import numpy as np

from . import se3
from .data import MOUNTS, Mount, PoseSet
from .result import Calibration

__all__ = [
    "DuplicatePoseWarning",
    "from_opencv_handeye",
    "from_opencv_robot_world",
    "load_calibration",
    "load_poses",
    "save_calibration",
    "save_poses",
    "to_opencv_handeye",
    "to_opencv_robot_world",
]

QUATERNION_ORDERS = ("xyzw", "wxyz")
POSE_FORMAT = "rigcal/poses"
CALIBRATION_FORMAT = "rigcal/calibration"
FORMAT_VERSION = 1

CONVENTION = (
    "T_a_b maps points in frame b to frame a. base_T_gripper is the robot forward kinematics, "
    "cam_T_target is what the pose detector reported. Lengths in metres."
)

_FIELDS = ("base_T_gripper", "cam_T_target")
_ROT_KEYS = tuple(f"r{i}{j}" for i in range(3) for j in range(3))
_TRANS_KEYS = ("tx", "ty", "tz")
_QUAT_KEYS = ("qx", "qy", "qz", "qw")
_BY_SUFFIX = {".json": "json", ".csv": "csv", ".npz": "npz"}

# tighter than this rejects files written with 9 decimals
_TOL = 1e-6

_DUPLICATE_TOL = 1e-9


class DuplicatePoseWarning(UserWarning):
    pass


def _read_format(path: Path) -> str:
    suffix = _BY_SUFFIX.get(path.suffix.lower())
    if suffix is not None:
        return suffix
    with path.open("rb") as f:
        head = f.read(512)
    if head[:4] == b"PK\x03\x04":
        return "npz"
    if head.lstrip()[:1] in (b"{", b"["):
        return "json"
    if b"base_T_gripper" in head:
        return "csv"
    raise ValueError(
        f"{path.name}: cannot tell what format this is from its name or its first bytes. "
        "Give it a .json, .csv or .npz extension."
    )


def _write_format(path: Path, what: str) -> str:
    suffix = _BY_SUFFIX.get(path.suffix.lower())
    if suffix is None:
        raise ValueError(
            f"{path.name}: name the file .json, .csv or .npz so the format of {what} is not a "
            "guess."
        )
    return suffix


def load_poses(path: str | Path, mount: Mount | None = None) -> PoseSet:
    path = Path(path)
    if mount is not None and mount not in MOUNTS:
        raise ValueError(f"mount must be one of {MOUNTS}, got {mount!r}")
    reader = {"json": _load_json_poses, "csv": _load_csv_poses, "npz": _load_npz_poses}
    return reader[_read_format(path)](path, mount)


def _load_json_poses(path: Path, mount: Mount | None) -> PoseSet:
    doc = _read_json(path)
    if isinstance(doc, list):
        meta: dict[str, Any] = {}
        records = doc
    elif isinstance(doc, dict):
        meta = doc
        _check_header(path, meta, POSE_FORMAT)
        records = meta.get("poses")
        if not isinstance(records, list):
            raise ValueError(
                f'{path.name}: expected a top-level "poses" list, or a bare JSON list of '
                f"records. Got keys {sorted(meta)}."
            )
    else:
        raise ValueError(f"{path.name}: expected a JSON object or list, got {type(doc).__name__}")

    mount = _agree_mount(path, meta.get("mount"), mount)
    order = meta.get("quaternion_order")
    n = len(records)
    if n == 0:
        raise ValueError(f"{path.name}: no pose records in the file")

    A = np.empty((n, 4, 4))
    B = np.empty((n, 4, 4))
    labels: list[str] = []
    stamps: list[float] = []
    for i, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(
                f"{path.name}: record {i} is a {type(record).__name__}, expected an object with "
                f"{_FIELDS[0]!r} and {_FIELDS[1]!r} keys"
            )
        A[i] = _json_transform(path, record, _FIELDS[0], order, i)
        B[i] = _json_transform(path, record, _FIELDS[1], order, i)
        if record.get("label") is not None:
            labels.append(str(record["label"]))
        if record.get("timestamp") is not None:
            stamps.append(_number(path, record["timestamp"], "timestamp", i))

    return _finalize(
        path,
        A,
        B,
        mount,
        _optional_column(path, stamps, n, "timestamp"),
        _optional_labels(path, labels, n),
    )


def _check_header(path: Path, doc: dict, expected: str) -> None:
    kind = doc.get("format")
    if kind is not None and kind != expected:
        raise ValueError(
            f"{path.name}: this file says format={kind!r}, but {expected!r} was expected. "
            "Point the loader at the right file - load_poses reads pose sets and "
            "load_calibration reads solved rigs, and they are not the same document."
        )
    version = doc.get("version")
    if version is None:
        return
    try:
        version = int(version)
    except (TypeError, ValueError):
        raise ValueError(
            f"{path.name}: version is {version!r}, expected an integer format version"
        ) from None
    if version > FORMAT_VERSION:
        raise ValueError(
            f"{path.name}: this file is format version {version} and this rigcal reads up to "
            f"{FORMAT_VERSION}. Upgrade rigcal, or re-export the file from the version that "
            "wrote it."
        )


def _read_json(path: Path) -> Any:
    try:
        with path.open(encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path.name}: not valid JSON ({exc})") from exc


def _json_transform(
    path: Path, record: dict, field: str, default_order: Any, i: int
) -> np.ndarray:
    if field not in record:
        raise ValueError(
            f"{path.name}: record {i} has no {field!r}. Every shot needs both {_FIELDS[0]!r} "
            f"and {_FIELDS[1]!r}; a shot whose detection failed must be dropped, not written "
            "out empty."
        )
    value = record[field]
    if isinstance(value, dict):
        return _json_quaternion_transform(path, record, value, field, default_order, i)
    try:
        M = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{path.name}: record {i} {field}: expected a 4x4 nested list of numbers, got a "
            f"ragged or non-numeric value ({exc})"
        ) from exc
    if M.shape != (4, 4):
        raise ValueError(
            f"{path.name}: record {i} {field}: expected a 4x4 nested list, got shape {M.shape}. "
            'A 3x4 or flat list is not accepted; use {"translation": ..., "quaternion": ...} '
            "if you do not have the full matrix."
        )
    return M


def _json_quaternion_transform(
    path: Path, record: dict, value: dict, field: str, default_order: Any, i: int
) -> np.ndarray:
    order = value.get("quaternion_order", record.get("quaternion_order", default_order))
    if order is None:
        raise ValueError(
            f"{path.name}: record {i} {field} is a translation/quaternion pair but the file "
            'never says which quaternion order it uses. Add "quaternion_order": "xyzw" (scipy, '
            'ROS geometry_msgs) or "wxyz" (Eigen constructor, transforms3d) at the top level. '
            "rigcal will not guess: the wrong order is still a unit quaternion and still a "
            "valid rotation, so nothing downstream can catch it."
        )
    if order not in QUATERNION_ORDERS:
        raise ValueError(
            f"{path.name}: quaternion_order must be one of {QUATERNION_ORDERS}, got {order!r}"
        )
    for key, size in (("translation", 3), ("quaternion", 4)):
        if key not in value:
            raise ValueError(f"{path.name}: record {i} {field} has no {key!r}")
        if np.asarray(value[key], dtype=float).size != size:
            raise ValueError(
                f"{path.name}: record {i} {field}: {key!r} needs {size} numbers, got "
                f"{np.asarray(value[key]).size}"
            )
    t = np.asarray(value["translation"], dtype=float)
    q = np.asarray(value["quaternion"], dtype=float)
    if not np.all(np.isfinite(q)) or np.linalg.norm(q) < 1e-12:
        raise ValueError(
            f"{path.name}: record {i} {field}: quaternion {q.tolist()} has no usable direction"
        )
    return se3.from_Rt(se3.quat_to_rot(q, scalar_first=order == "wxyz"), t)


def _load_csv_poses(path: Path, mount: Mount | None) -> PoseSet:
    with path.open(encoding="utf-8", newline="") as f:
        lines = f.readlines()
    # only above the header, a label may start with # too
    banner = 0
    while banner < len(lines) and lines[banner].lstrip().startswith("#"):
        banner += 1
    rows = list(csv.DictReader(lines[banner:]))
    if not rows:
        nothing_else = " Every line in it is a '#' comment." if banner else ""
        raise ValueError(
            f"{path.name}: no data rows.{nothing_else} Expected a header naming every column "
            f"({_FIELDS[0]}_r00 .. {_FIELDS[0]}_r22, {_FIELDS[0]}_tx .. and the same for "
            f"{_FIELDS[1]}) and one row per shot."
        )

    seen = sorted({str(row.get("mount")) for row in rows})
    if len(seen) > 1:
        raise ValueError(
            f"{path.name}: the mount column is not the same on every row ({seen}). "
            "One file is one rig."
        )
    mount = _agree_mount(path, rows[0].get("mount"), mount)

    n = len(rows)
    A = np.stack([_csv_transform(path, rows[i], _FIELDS[0], i) for i in range(n)])
    B = np.stack([_csv_transform(path, rows[i], _FIELDS[1], i) for i in range(n)])
    labels = (
        [_text(path, rows[i].get("label"), "label", i) for i in range(n)]
        if "label" in rows[0]
        else []
    )
    stamps = (
        [_number(path, rows[i].get("timestamp"), "timestamp", i) for i in range(n)]
        if "timestamp" in rows[0]
        else []
    )
    return _finalize(
        path,
        A,
        B,
        mount,
        _optional_column(path, stamps, n, "timestamp"),
        _optional_labels(path, labels, n),
    )


def _csv_transform(path: Path, row: dict, field: str, i: int) -> np.ndarray:
    if all(f"{field}_{k}" in row for k in _ROT_KEYS):
        flat = [_number(path, row[f"{field}_{k}"], f"{field}_{k}", i) for k in _ROT_KEYS]
        R = np.asarray(flat).reshape(3, 3)
    elif all(f"{field}_{k}" in row for k in _QUAT_KEYS):
        q = np.asarray([_number(path, row[f"{field}_{k}"], f"{field}_{k}", i) for k in _QUAT_KEYS])
        if np.linalg.norm(q) < 1e-12:
            raise ValueError(f"{path.name}: row {i}: quaternion for {field} is all zeros")
        R = se3.quat_to_rot(q, scalar_first=False)
    else:
        raise ValueError(
            f"{path.name}: no columns for {field}. Expected either "
            f"{field}_r00 .. {field}_r22 or {field}_qx .. {field}_qw, plus {field}_tx, "
            f"{field}_ty, {field}_tz. Found: {sorted(k for k in row if k)}"
        )
    t = np.asarray([_number(path, row.get(f"{field}_{k}"), f"{field}_{k}", i) for k in _TRANS_KEYS])
    return se3.from_Rt(R, t)


def _text(path: Path, value: Any, column: str, i: int) -> str:
    if value is None:
        raise ValueError(
            f"{path.name}: row {i} has no value in column {column!r}. Short rows are usually a "
            "file that was truncated while it was being written."
        )
    return str(value)


def _number(path: Path, value: Any, column: str, i: int) -> float:
    if value is None or value == "":
        raise ValueError(
            f"{path.name}: row {i} has no value in column {column!r}. Short rows are usually a "
            "file that was truncated while it was being written."
        )
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{path.name}: row {i}, column {column!r}: {value!r} is not a number"
        ) from exc


def _load_npz_poses(path: Path, mount: Mount | None) -> PoseSet:
    with np.load(path, allow_pickle=False) as z:
        missing = [k for k in _FIELDS if k not in z.files]
        if missing:
            raise ValueError(
                f"{path.name}: missing array(s) {missing}. A rigcal .npz holds {_FIELDS[0]!r} "
                f"and {_FIELDS[1]!r} as (N, 4, 4) float arrays, plus 'mount' and optionally "
                f"'timestamps' and 'labels'. This file has {sorted(z.files)}."
            )
        A = np.asarray(z[_FIELDS[0]], dtype=float)
        B = np.asarray(z[_FIELDS[1]], dtype=float)
        file_mount = str(z["mount"].item()) if "mount" in z.files else None
        stamps = np.asarray(z["timestamps"], dtype=float) if "timestamps" in z.files else None
        labels = [str(s) for s in z["labels"]] if "labels" in z.files else []

    for name, T in zip(_FIELDS, (A, B), strict=True):
        if T.ndim != 3 or T.shape[1:] != (4, 4):
            raise ValueError(f"{path.name}: {name} has shape {T.shape}, expected (N, 4, 4)")
    n = len(A)
    if stamps is not None and stamps.shape != (n,):
        raise ValueError(
            f"{path.name}: timestamps has shape {stamps.shape}, expected ({n},) to match the "
            "pose count"
        )
    return _finalize(
        path, A, B, _agree_mount(path, file_mount, mount), stamps, _optional_labels(path, labels, n)
    )


def _agree_mount(path: Path, in_file: Any, given: Mount | None) -> Mount:
    if in_file is not None and in_file not in MOUNTS:
        raise ValueError(f"{path.name}: mount is {in_file!r}, expected one of {MOUNTS}")
    if in_file is None and given is None:
        raise ValueError(
            f"{path.name}: the file does not say which rig this is. Pass "
            "mount='eye_in_hand' (camera on the gripper) or mount='eye_to_hand' (camera on the "
            "workcell) to load_poses. The two solve for different transforms, so there is no "
            "safe default."
        )
    if in_file is not None and given is not None and in_file != given:
        raise ValueError(
            f"{path.name}: the file says mount={in_file!r} but you passed mount={given!r}. "
            "Drop the argument to use the file, or fix whichever one is wrong."
        )
    return in_file if in_file is not None else given


def _optional_labels(path: Path, labels: list[str], n: int) -> tuple[str, ...] | None:
    if not labels:
        return None
    if len(labels) != n:
        raise ValueError(
            f"{path.name}: {len(labels)} of {n} shots have a label. Label all of them or none - "
            "a partly labelled file cannot be traced back to its images."
        )
    return tuple(labels)


def _optional_column(path: Path, values: list[float], n: int, name: str) -> np.ndarray | None:
    if not values:
        return None
    if len(values) != n:
        raise ValueError(
            f"{path.name}: {len(values)} of {n} shots have a {name}. Give all of them one or "
            "none."
        )
    return np.asarray(values, dtype=float)


def _finalize(
    path: Path,
    A: np.ndarray,
    B: np.ndarray,
    mount: Mount,
    timestamps: np.ndarray | None,
    labels: tuple[str, ...] | None,
) -> PoseSet:
    if len(A) != len(B):
        raise ValueError(
            f"{path.name}: {len(A)} robot poses but {len(B)} camera poses. They are matched "
            "pairs, so one of the two chains dropped a shot - most often a detection that "
            "failed and was skipped on one side only."
        )
    _check_stack(path, A, _FIELDS[0], labels)
    _check_stack(path, B, _FIELDS[1], labels)
    _check_timestamps(path, timestamps, labels)
    poses = PoseSet(A, B, mount=mount, timestamps=timestamps, labels=labels)
    _warn_on_duplicates(path, poses)
    return poses


def _label(labels: tuple[str, ...] | None, i: int) -> str:
    return labels[i] if labels is not None else f"#{i}"


def _check_stack(
    path: Path, T: np.ndarray, field: str, labels: tuple[str, ...] | None
) -> None:
    finite = np.all(np.isfinite(T), axis=(1, 2))
    if not np.all(finite):
        rows = np.flatnonzero(~finite)
        i = int(rows[0])
        raise ValueError(
            f"{path.name}: {field} is not finite in {len(rows)} shot(s), first at row {i} "
            f"({_label(labels, i)}). A NaN here is a detection that failed and got written out "
            "anyway; drop those shots where they are produced."
        )
    ok = np.atleast_1d(se3.is_se3(T, tol=_TOL))
    if np.all(ok):
        return
    rows = np.flatnonzero(~ok)
    i = int(rows[0])
    R = T[i, :3, :3]
    orth = float(np.max(np.abs(R.T @ R - np.eye(3))))
    det = float(np.linalg.det(R))
    bottom = float(np.max(np.abs(T[i, 3] - np.array([0.0, 0.0, 0.0, 1.0]))))
    raise ValueError(
        f"{path.name}: {field} at row {i} ({_label(labels, i)}) is not a rigid transform "
        f"({len(rows)} of {len(T)} rows are not): max|R^T R - I| = {orth:.2e}, "
        f"det(R) = {det:.6f}, bottom row off by {bottom:.2e}. A determinant near -1 means the "
        "rotation was "
        "transposed or came from a left-handed frame; a small orthonormality error means the "
        "file was written with too few digits. Fix the source, or run the rotation through "
        "rigcal.se3.project_so3 if you accept the rounding."
    )


def _check_timestamps(
    path: Path, timestamps: np.ndarray | None, labels: tuple[str, ...] | None
) -> None:
    if timestamps is None:
        return
    finite = np.isfinite(np.asarray(timestamps, dtype=float))
    if np.all(finite):
        return
    rows = np.flatnonzero(~finite)
    i = int(rows[0])
    raise ValueError(
        f"{path.name}: timestamp is not finite in {len(rows)} shot(s), first at row {i} "
        f"({_label(labels, i)}). That is a capture loop that wrote out a frame it never got a "
        "clock reading for; drop those shots, or carry no timestamps at all."
    )


def _warn_on_duplicates(path: Path, poses: PoseSet) -> None:
    flat = np.concatenate(
        [poses.base_T_gripper.reshape(len(poses), 16), poses.cam_T_target.reshape(len(poses), 16)],
        axis=1,
    )
    # + 0.0 turns -0.0 into 0.0, np.unique compares the bytes
    _, inverse = np.unique(np.round(flat / _DUPLICATE_TOL) + 0.0, axis=0, return_inverse=True)
    groups: dict[int, list[int]] = {}
    for row, key in enumerate(np.asarray(inverse).ravel().tolist()):
        groups.setdefault(key, []).append(row)
    dups = [g for g in groups.values() if len(g) > 1]
    if not dups:
        return
    shown = ", ".join(
        " == ".join(f"{i} ({poses.label(i)})" for i in group) for group in dups[:3]
    )
    warnings.warn(
        f"{path.name}: {len(dups)} set(s) of identical shots: {shown}"
        f"{' ...' if len(dups) > 3 else ''}. Repeated shots add no constraint and usually mean "
        "the capture loop saved the same frame twice or the robot had not settled. Drop them "
        "with PoseSet.subset() before solving.",
        DuplicatePoseWarning,
        stacklevel=5,
    )


def save_poses(poses: PoseSet, path: str | Path) -> None:
    if not isinstance(poses, PoseSet):
        raise TypeError(f"save_poses() takes a PoseSet, got {type(poses).__name__}")
    path = Path(path)
    writer = {"json": _save_json_poses, "csv": _save_csv_poses, "npz": _save_npz_poses}
    which = _write_format(path, "a pose set")
    _check_timestamps(path, poses.timestamps, poses.labels)
    writer[which](poses, path)


def _save_json_poses(poses: PoseSet, path: Path) -> None:
    records = []
    for i in range(len(poses)):
        record: dict[str, Any] = {}
        if poses.labels is not None:
            record["label"] = poses.labels[i]
        if poses.timestamps is not None:
            record["timestamp"] = float(poses.timestamps[i])
        record[_FIELDS[0]] = poses.base_T_gripper[i].tolist()
        record[_FIELDS[1]] = poses.cam_T_target[i].tolist()
        records.append(record)
    _write_json(
        path,
        {
            "format": POSE_FORMAT,
            "version": FORMAT_VERSION,
            "mount": poses.mount,
            "convention": CONVENTION,
            "poses": records,
        },
    )


def _write_json(path: Path, doc: dict[str, Any]) -> None:
    path.write_text(_render_json(doc, "", path.name) + "\n", encoding="utf-8", newline="\n")


def _render_json(value: Any, pad: str, where: str) -> str:
    # json.dumps(indent=2), but a list of numbers stays on one line
    if isinstance(value, dict):
        if not value:
            return "{}"
        inner = pad + "  "
        body = ",\n".join(
            f"{inner}{json.dumps(str(k))}: {_render_json(v, inner, f'{where}.{k}')}"
            for k, v in value.items()
        )
        return "{\n" + body + "\n" + pad + "}"
    if isinstance(value, (list, tuple)):
        if not value:
            return "[]"
        if all(type(v) in (int, float) for v in value):
            one_line = (_render_number(v, f"{where}[{i}]") for i, v in enumerate(value))
            return "[" + ", ".join(one_line) + "]"
        inner = pad + "  "
        body = ",\n".join(
            f"{inner}{_render_json(v, inner, f'{where}[{i}]')}" for i, v in enumerate(value)
        )
        return "[\n" + body + "\n" + pad + "]"
    if isinstance(value, float):
        return _render_number(value, where)
    return json.dumps(value)


def _render_number(value: float, where: str) -> str:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(
            f"{where} is {value}. JSON has no NaN or Infinity: writing one bare produces a file "
            "that only Python reads back, and every other language's parser rejects the whole "
            "document. Drop the shot that produced it rather than serialising it."
        )
    return json.dumps(value)


def _save_csv_poses(poses: PoseSet, path: Path) -> None:
    header = []
    if poses.labels is not None:
        header.append("label")
    if poses.timestamps is not None:
        header.append("timestamp")
    header.append("mount")
    for field in _FIELDS:
        header += [f"{field}_{k}" for k in (*_ROT_KEYS, *_TRANS_KEYS)]

    with path.open("w", encoding="utf-8", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(header)
        for i in range(len(poses)):
            row: list[Any] = []
            if poses.labels is not None:
                row.append(poses.labels[i])
            if poses.timestamps is not None:
                row.append(float(poses.timestamps[i]))
            row.append(poses.mount)
            for T in (poses.base_T_gripper[i], poses.cam_T_target[i]):
                row += [float(v) for v in T[:3, :3].ravel()]
                row += [float(v) for v in T[:3, 3]]
            out.writerow(row)


def _save_npz_poses(poses: PoseSet, path: Path) -> None:
    arrays: dict[str, np.ndarray] = {
        _FIELDS[0]: poses.base_T_gripper,
        _FIELDS[1]: poses.cam_T_target,
        "mount": np.asarray(poses.mount),
    }
    if poses.timestamps is not None:
        arrays["timestamps"] = poses.timestamps
    if poses.labels is not None:
        arrays["labels"] = np.asarray(poses.labels)
    with path.open("wb") as f:
        np.savez(f, **arrays)


def save_calibration(cal: Calibration, path: str | Path) -> None:
    if not isinstance(cal, Calibration):
        raise TypeError(f"save_calibration() takes a Calibration, got {type(cal).__name__}")
    path = Path(path)
    if _write_format(path, "a calibration") != "json":
        raise ValueError(f"{path.name}: calibrations are written as JSON; use a .json name")

    x_name, z_name = cal.names()
    doc: dict[str, Any] = {
        "format": CALIBRATION_FORMAT,
        "version": FORMAT_VERSION,
        "method": cal.method,
        "mount": cal.mount,
        "n_shots": int(cal.n_shots),
        "n_motions": int(cal.n_motions),
        "X_name": x_name,
        "X": cal.X.tolist(),
    }
    if cal.Z is not None:
        doc["Z_name"] = z_name
        doc["Z"] = cal.Z.tolist()
    for name in ("cov", "cov_Z", "cov_XZ"):
        C = getattr(cal, name)
        if C is not None:
            doc[name] = C.tolist()
    if cal.inliers is not None:
        doc["inliers"] = np.asarray(cal.inliers).tolist()
    if cal.residuals is not None:
        doc["residuals"] = np.asarray(cal.residuals).tolist()
    if cal.converged is not None:
        doc["converged"] = bool(cal.converged)
    if cal.iterations is not None:
        doc["iterations"] = int(cal.iterations)
    if cal.warnings:
        doc["warnings"] = list(cal.warnings)
    if cal.info:
        doc["info"] = _jsonable(cal.info)
    _write_json(path, doc)


def load_calibration(path: str | Path) -> Calibration:
    path = Path(path)
    doc = _read_json(path)
    if not isinstance(doc, dict):
        raise ValueError(f"{path.name}: expected a JSON object, got {type(doc).__name__}")
    _check_header(path, doc, CALIBRATION_FORMAT)
    for key in ("X", "mount", "method"):
        if key not in doc:
            raise ValueError(
                f"{path.name}: no {key!r} field. This does not look like a calibration written "
                "by rigcal.io.save_calibration."
            )
    mount = doc["mount"]
    if mount not in MOUNTS:
        raise ValueError(f"{path.name}: mount is {mount!r}, expected one of {MOUNTS}")

    return Calibration(
        X=_square(path, doc["X"], 4, "X"),
        mount=mount,
        method=str(doc["method"]),
        Z=None if doc.get("Z") is None else _square(path, doc["Z"], 4, "Z"),
        n_shots=int(doc.get("n_shots", 0)),
        n_motions=int(doc.get("n_motions", 0)),
        cov=None if doc.get("cov") is None else _square(path, doc["cov"], 6, "cov"),
        cov_Z=None if doc.get("cov_Z") is None else _square(path, doc["cov_Z"], 6, "cov_Z"),
        cov_XZ=None if doc.get("cov_XZ") is None else _square(path, doc["cov_XZ"], 6, "cov_XZ"),
        inliers=None if doc.get("inliers") is None else np.asarray(doc["inliers"], dtype=bool),
        residuals=(
            None if doc.get("residuals") is None else np.asarray(doc["residuals"], dtype=float)
        ),
        converged=None if doc.get("converged") is None else bool(doc["converged"]),
        iterations=None if doc.get("iterations") is None else int(doc["iterations"]),
        warnings=tuple(str(w) for w in doc.get("warnings") or ()),
        info=dict(doc.get("info") or {}),
    )


def _square(path: Path, value: Any, size: int, name: str) -> np.ndarray:
    M = np.asarray(value, dtype=float)
    if M.shape != (size, size):
        raise ValueError(
            f"{path.name}: {name} has shape {M.shape}, expected ({size}, {size})"
        )
    return M


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def to_opencv_handeye(poses: PoseSet) -> dict[str, np.ndarray]:
    """For cv2.calibrateHandEye. Pass method by name or you get Tsai (opencv#27625)"""
    _check_poses(poses, "to_opencv_handeye")
    robot = (
        poses.base_T_gripper
        if poses.mount == "eye_in_hand"
        else se3.inverse(poses.base_T_gripper)
    )
    R_g, t_g = se3.to_Rt(robot)
    R_t, t_t = se3.to_Rt(poses.cam_T_target)
    return {
        "R_gripper2base": np.ascontiguousarray(R_g),
        "t_gripper2base": np.ascontiguousarray(t_g)[..., None],
        "R_target2cam": np.ascontiguousarray(R_t),
        "t_target2cam": np.ascontiguousarray(t_t)[..., None],
    }


def from_opencv_handeye(
    R_cam2gripper: np.ndarray, t_cam2gripper: np.ndarray, mount: Mount
) -> np.ndarray:
    """X = gripper_T_cam for eye_in_hand, but Z = base_T_cam for eye_to_hand"""
    _check_mount(mount, "from_opencv_handeye")
    return _transform_from_opencv(R_cam2gripper, t_cam2gripper, "cam2gripper")


def to_opencv_robot_world(poses: PoseSet) -> dict[str, np.ndarray]:
    """For cv2.calibrateRobotWorldHandEye, whose "world" is the board"""
    _check_poses(poses, "to_opencv_robot_world")
    robot = (
        se3.inverse(poses.base_T_gripper)
        if poses.mount == "eye_in_hand"
        else poses.base_T_gripper
    )
    R_w, t_w = se3.to_Rt(poses.cam_T_target)
    R_b, t_b = se3.to_Rt(robot)
    return {
        "R_world2cam": np.ascontiguousarray(R_w),
        "t_world2cam": np.ascontiguousarray(t_w)[..., None],
        "R_base2gripper": np.ascontiguousarray(R_b),
        "t_base2gripper": np.ascontiguousarray(t_b)[..., None],
    }


def from_opencv_robot_world(
    R_base2world: np.ndarray,
    t_base2world: np.ndarray,
    R_gripper2cam: np.ndarray,
    t_gripper2cam: np.ndarray,
    mount: Mount,
) -> tuple[np.ndarray, np.ndarray]:
    """(X, Z). For eye_to_hand OpenCV's base is our gripper, so the two swap"""
    _check_mount(mount, "from_opencv_robot_world")
    world = se3.inverse(_transform_from_opencv(R_base2world, t_base2world, "base2world"))
    cam = se3.inverse(_transform_from_opencv(R_gripper2cam, t_gripper2cam, "gripper2cam"))
    return (cam, world) if mount == "eye_in_hand" else (world, cam)


def _check_poses(poses: PoseSet, who: str) -> None:
    if not isinstance(poses, PoseSet):
        raise TypeError(f"{who}() takes a PoseSet, got {type(poses).__name__}")


def _check_mount(mount: Any, who: str) -> None:
    if mount not in MOUNTS:
        raise ValueError(
            f"{who}(): mount must be one of {MOUNTS}, got {mount!r}. It decides what the "
            "OpenCV output means, so it cannot be defaulted."
        )


def _transform_from_opencv(R: np.ndarray, t: np.ndarray, name: str) -> np.ndarray:
    R = np.asarray(R, dtype=float)
    if R.shape != (3, 3):
        raise ValueError(
            f"{name}: expected a (3, 3) rotation matrix, got shape {R.shape}. OpenCV returns a "
            "matrix here; if you have a 3-vector it is a Rodrigues vector and needs "
            "cv2.Rodrigues (or rigcal.se3.exp_so3) first."
        )
    t = np.asarray(t, dtype=float).ravel()
    if t.size != 3:
        raise ValueError(f"{name}: expected 3 translation components, got {t.size}")
    return se3.assert_se3(se3.from_Rt(R, t), name=name)
