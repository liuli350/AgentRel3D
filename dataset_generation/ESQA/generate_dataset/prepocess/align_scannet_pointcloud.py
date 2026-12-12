from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


PLY_NUMPY_DTYPES = {
    "char": "i1",
    "int8": "i1",
    "uchar": "u1",
    "uint8": "u1",
    "short": "i2",
    "int16": "i2",
    "ushort": "u2",
    "uint16": "u2",
    "int": "i4",
    "int32": "i4",
    "uint": "u4",
    "uint32": "u4",
    "float": "f4",
    "float32": "f4",
    "double": "f8",
    "float64": "f8",
}


def find_one(scene_dir, patterns, description):
    matches: list[Path] = []
    for pattern in patterns:
        matches.extend(sorted(scene_dir.glob(pattern)))
    unique = sorted(set(matches))
    if not unique:
        raise FileNotFoundError(f"Cannot find {description} in {scene_dir}")
    return unique[0]


def scene_dirs_from_input(path, scene_id):
    if scene_id:
        return [path / scene_id] if path.name != scene_id else [path]
    if (path / f"{path.name}.txt").exists():
        return [path]
    return sorted(child for child in path.iterdir() if child.is_dir() and (child / f"{child.name}.txt").exists())


def parse_axis_alignment(meta_path):
    for line in meta_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("axisAlignment"):
            values = [float(item) for item in line.split("=", 1)[1].split()]
            if len(values) != 16:
                raise ValueError(f"axisAlignment should contain 16 floats: {meta_path}")
            return np.asarray(values, dtype=np.float64).reshape(4, 4)
    raise ValueError(f"No axisAlignment found in {meta_path}")


def parse_ply_header(ply_path):
    fmt = ""
    vertex_count = 0
    vertex_properties: list[tuple[str, str]] = []
    current_element = None
    with ply_path.open("rb") as f:
        if f.readline().decode("ascii", errors="replace").strip() != "ply":
            raise ValueError(f"Not a PLY file: {ply_path}")
        while True:
            line = f.readline().decode("ascii", errors="replace").strip()
            if not line:
                raise ValueError(f"PLY header missing end_header: {ply_path}")
            if line == "end_header":
                return fmt, vertex_count, vertex_properties, f.tell()
            parts = line.split()
            if not parts or parts[0] == "comment":
                continue
            if parts[0] == "format":
                fmt = parts[1]
            elif parts[0] == "element":
                current_element = parts[1]
                if current_element == "vertex":
                    vertex_count = int(parts[2])
            elif parts[0] == "property" and current_element == "vertex":
                if parts[1] == "list":
                    raise ValueError("List vertex properties are not supported")
                vertex_properties.append((parts[2], parts[1]))


def numpy_dtype_for_props(props, endian):
    return np.dtype([(name, endian + PLY_NUMPY_DTYPES[ply_type]) for name, ply_type in props])


def read_ply_vertices(ply_path):
    fmt, vertex_count, props, offset = parse_ply_header(ply_path)
    names = [name for name, _ in props]
    for required in ("x", "y", "z"):
        if required not in names:
            raise ValueError(f"PLY vertex property '{required}' missing: {ply_path}")

    if fmt == "ascii":
        rows = []
        with ply_path.open("rb") as f:
            f.seek(offset)
            for _ in range(vertex_count):
                rows.append(f.readline().decode("ascii").split())
        dtype = numpy_dtype_for_props(props, "<")
        vertices = np.empty(vertex_count, dtype=dtype)
        for row_index, row in enumerate(rows):
            for prop_index, (name, ply_type) in enumerate(props):
                value = float(row[prop_index]) if PLY_NUMPY_DTYPES[ply_type].startswith("f") else int(row[prop_index])
                vertices[name][row_index] = value
        return vertices, props

    endian = "<" if fmt == "binary_little_endian" else ">" if fmt == "binary_big_endian" else None
    if endian is None:
        raise ValueError(f"Unsupported PLY format {fmt}: {ply_path}")
    dtype = numpy_dtype_for_props(props, endian)
    with ply_path.open("rb") as f:
        f.seek(offset)
        return np.fromfile(f, dtype=dtype, count=vertex_count), props


def apply_axis_alignment(vertices, axis_alignment):
    xyz = np.column_stack([
        vertices["x"].astype(np.float64),
        vertices["y"].astype(np.float64),
        vertices["z"].astype(np.float64),
    ])
    xyz_h = np.c_[xyz, np.ones((xyz.shape[0], 1), dtype=np.float64)]
    return (xyz_h @ axis_alignment.T)[:, :3]


def write_aligned_point_ply(out_path, vertices, aligned_xyz):
    color_names = [name for name in ("red", "green", "blue", "alpha") if name in vertices.dtype.names]
    dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4")] + [(name, "u1") for name in color_names])
    output = np.empty(len(vertices), dtype=dtype)
    output["x"] = aligned_xyz[:, 0].astype(np.float32)
    output["y"] = aligned_xyz[:, 1].astype(np.float32)
    output["z"] = aligned_xyz[:, 2].astype(np.float32)
    for name in color_names:
        output[name] = vertices[name].astype(np.uint8)

    header = [
        "ply",
        "format binary_little_endian 1.0",
        "comment generated by align_scannet_pointcloud.py",
        f"element vertex {len(output)}",
        "property float x",
        "property float y",
        "property float z",
    ]
    for name in color_names:
        header.append(f"property uchar {name}")
    header.append("end_header")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(("\n".join(header) + "\n").encode("ascii"))
        output.tofile(f)


def align_scene(scene_dir, out_dir):
    scene_id = scene_dir.name
    meta_path = find_one(scene_dir, [f"{scene_id}.txt", "*.txt"], "metadata txt")
    ply_path = find_one(scene_dir, [f"{scene_id}_vh_clean_2.ply", "*_vh_clean_2.ply"], "mesh ply")
    axis_alignment = parse_axis_alignment(meta_path)
    vertices, _ = read_ply_vertices(ply_path)
    aligned_xyz = apply_axis_alignment(vertices, axis_alignment)
    destination_dir = out_dir or scene_dir
    out_path = destination_dir / f"{scene_id}_vh_clean_2_aligned.ply"
    write_aligned_point_ply(out_path, vertices, aligned_xyz)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path, help="A ScanNet scene folder or the scans folder.")
    parser.add_argument("--scene-id", default=None, help="Optional scene id when path is the scans folder.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory. Defaults to each scene folder.")
    args = parser.parse_args()

    scene_dirs = scene_dirs_from_input(args.path.resolve(), args.scene_id)
    if not scene_dirs:
        raise FileNotFoundError(f"No ScanNet scenes found under {args.path}")
    for scene_dir in scene_dirs:
        out_path = align_scene(scene_dir, args.out_dir.resolve() if args.out_dir else None)
        print(f"[done] {scene_dir.name}: {out_path}")


if __name__ == "__main__":
    main()
