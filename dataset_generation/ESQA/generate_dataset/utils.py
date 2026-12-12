import json
import argparse
from functools import lru_cache
from pathlib import Path


import math
import plyfile
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

ROOT_PATH = Path(__file__).resolve().parent.parent
SCENE_DATA_ROOT = ROOT_PATH / "datasets" / "scenedata"
DATASETS = "scannet"
MAX_RANDOM_TRIAL = 100
DEFAULT_HEIGHT_OFFSET = 0.05
POINT_SAMPLE_RATIO = 0.2
SCANNETPP_FILTER_RATE = 0.04
FLOOR_CACHE: dict[str, np.ndarray] = {}

def scene_scan_dir(scene_id):
    '''
    Returns the path to the scan directory for a given datasets.
    '''
    SCENE_PATH = SCENE_DATA_ROOT / DATASETS / scene_id
    if SCENE_PATH.exists():
        return SCENE_PATH
    raise FileNotFoundError(f"Cannot find scans directory for {DATASETS}")


def scene_bbox_path(scene_id):
    '''
    Returns the path to the processed bbox JSON file (with floor class) for a given scene_id.
    '''
    candidates = [
        SCENE_DATA_ROOT / DATASETS / scene_id / f"{scene_id}_aligned_bbox.json",
        SCENE_DATA_ROOT / DATASETS / scene_id / "scans" / f"bboxes_axis_aligned_simple_filtered.json"
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"Cannot find processed bbox JSON for scene {scene_id}")


def load_json(path):
    '''
    Load JSON.
    '''
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def bbox_center_length_to_corners(bbox_center, bbox_length):
    '''
    convert bbox center and length format to 8 corners.
    '''
    center = np.array(bbox_center, dtype=float)
    lengths = np.array(bbox_length, dtype=float)
    half_lengths = lengths / 2.0

    corners = []
    for z_sign in [-1, 1]:
        for y_sign in [-1, 1]:
            for x_sign in [-1, 1]:
                offset = np.array([
                    x_sign * half_lengths[0],
                    y_sign * half_lengths[1],
                    z_sign * half_lengths[2],
                ])
                corners.append((center + offset).tolist())
    return corners


def bbox_bottom_z(box):
    corners = box.get("bbox_corners")
    if isinstance(corners, list) and corners:
        return min(float(corner[2]) for corner in corners)
    return float(box["bbox_center"][2]) - float(box["bbox_length"][2]) / 2.0


def bbox_top_z(box):
    corners = box.get("bbox_corners")
    if isinstance(corners, list) and corners:
        return max(float(corner[2]) for corner in corners)
    return float(box["bbox_center"][2]) + float(box["bbox_length"][2]) / 2.0


def bbox_height(box):
    return bbox_top_z(box) - bbox_bottom_z(box)


def bbox_center_xy(box):
    return float(box["bbox_center"][0]), float(box["bbox_center"][1])


def bbox_xy_bounds(box, expand=0.0):
    corners = box.get("bbox_corners")
    if isinstance(corners, list) and corners:
        xs = [float(corner[0]) for corner in corners]
        ys = [float(corner[1]) for corner in corners]
        return min(xs) - expand, max(xs) + expand, min(ys) - expand, max(ys) + expand

    cx, cy = float(box["bbox_center"][0]), float(box["bbox_center"][1])
    lx, ly = float(box["bbox_length"][0]), float(box["bbox_length"][1])
    return cx - lx / 2.0 - expand, cx + lx / 2.0 + expand, cy - ly / 2.0 - expand, cy + ly / 2.0 + expand


def _convex_hull(points):
    """Compute convex hull of 2D point set.

    Uses monotone chain algorithm to compress input point set into convex polygon surrounding its outer contour.

    Args:
        points: List of 2D points.

    Returns:
        List of points ordered by convex hull boundary."""
    unique = sorted(set(points))
    if len(unique) <= 1:
        return unique

    def cross(
        origin: tuple[float, float],
        a: tuple[float, float],
        b: tuple[float, float],
    ) -> float:
        """Compute 2D vector cross product to determine three-point orientation.

        Args:
            origin: Starting point.
            a: First direction point.
            b: Second direction point.

        Returns:
            Positive for counterclockwise turn, negative for clockwise turn, 0 for collinear."""
        return (a[0] - origin[0]) * (b[1] - origin[1]) - (a[1] - origin[1]) * (b[0] - origin[0])

    lower: list[tuple[float, float]] = []
    for point in unique:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0:
            lower.pop()
        lower.append(point)

    upper: list[tuple[float, float]] = []
    for point in reversed(unique):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0:
            upper.pop()
        upper.append(point)

    return lower[:-1] + upper[:-1]


def bbox_xy_corners(box, expand=0.0):
    """Get bbox polygon contour on XY plane.

    If bbox_corners exists, take its XY projection and compute convex hull; if no corners, use axis-aligned bounding rectangle. When expand > 0, expands contour outward from center.

    Args:
        box: Single bbox dictionary.
        expand: Distance to expand contour outward.

    Returns:
        List of polygon vertices on XY plane."""
    corners = box.get("bbox_corners")
    if isinstance(corners, list) and corners:
        hull = _convex_hull([(float(corner[0]), float(corner[1])) for corner in corners])
        if expand <= 0.0 or not hull:
            return hull
        cx, cy = bbox_center_xy(box)
        expanded = []
        for x, y in hull:
            dx, dy = x - cx, y - cy
            length = math.hypot(dx, dy)
            if length <= 1e-12:
                expanded.append((x, y))
            else:
                expanded.append((x + dx / length * expand, y + dy / length * expand))
        return expanded

    min_x, max_x, min_y, max_y = bbox_xy_bounds(box, expand=expand)
    return [(min_x, min_y), (max_x, min_y), (max_x, max_y), (min_x, max_y)]


def load_bboxes_for_scene(scene_id: str) -> list[dict]:
    data = load_json(scene_bbox_path(scene_id))
    if not isinstance(data, list):
        raise ValueError(f"Expected bbox list in {scene_bbox_path(scene_id)}")
    return data


def _orientation(
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
) -> float:
    """Compute signed area/orientation relationship of three points.

    Args:
        a, b, c: Three 2D points.

    Returns:
        Positive, negative, or 0 for different orientations or collinearity, used for segment intersection testing."""
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _on_segment(
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
) -> bool:
    """Determine if point c is within bounding range of segment ab.

    This function is typically used with collinearity testing.

    Args:
        a, b: Segment endpoints.
        c: Point to test.

    Returns:
        True if c is within coordinate range of segment ab."""
    return (
        min(a[0], b[0]) - 1e-12 <= c[0] <= max(a[0], b[0]) + 1e-12
        and min(a[1], b[1]) - 1e-12 <= c[1] <= max(a[1], b[1]) + 1e-12
    )


def segments_intersect(
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
    d: tuple[float, float],
) -> bool:
    """Determine if two 2D segments intersect.

    Handles both general intersection and collinear overlap/endpoint contact cases.

    Args:
        a, b: First segment endpoints.
        c, d: Second segment endpoints.

    Returns:
        True if the two segments intersect."""
    o1 = _orientation(a, b, c)
    o2 = _orientation(a, b, d)
    o3 = _orientation(c, d, a)
    o4 = _orientation(c, d, b)
    if o1 * o2 < 0.0 and o3 * o4 < 0.0:
        return True
    return (
        abs(o1) <= 1e-12 and _on_segment(a, b, c)
        or abs(o2) <= 1e-12 and _on_segment(a, b, d)
        or abs(o3) <= 1e-12 and _on_segment(c, d, a)
        or abs(o4) <= 1e-12 and _on_segment(c, d, b)
    )


def point_in_polygon(point, polygon):
    """Determine if 2D point is inside polygon.

    Uses ray casting method for point-in-polygon test.

    Args:
        point: Point to test (x, y).
        polygon: List of polygon vertices.

    Returns:
        True if point is inside polygon or near boundary, False otherwise."""
    x, y = point
    inside = False
    count = len(polygon)
    if count < 3:
        return False
    j = count - 1
    for i in range(count):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        if ((yi > y) != (yj > y)) and x <= (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi:
            inside = not inside
        j = i
    return inside


def segment_intersects_polygon(
    start: tuple[float, float],
    end: tuple[float, float],
    polygon: list[tuple[float, float]],
) -> bool:
    """Determine if segment intersects with polygon.

    Returns True if segment endpoints are inside polygon, or if segment intersects with any polygon edge.

    Args:
        start: Segment start point.
        end: Segment end point.
        polygon: List of polygon vertices.

    Returns:
        True if segment has intersection with polygon."""
    if point_in_polygon(start, polygon) or point_in_polygon(end, polygon):
        return True
    for i, point in enumerate(polygon):
        next_point = polygon[(i + 1) % len(polygon)]
        if segments_intersect(start, end, point, next_point):
            return True
    return False


def _closest_point_on_segment(
    point: tuple[float, float],
    start: tuple[float, float],
    end: tuple[float, float],
) -> tuple[float, float]:
    """Compute closest point on segment to given point.

    Args:
        point: Query point.
        start: Segment start point.
        end: Segment end point.

    Returns:
        2D point on segment closest to point."""
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    length_sq = dx * dx + dy * dy
    if length_sq <= 1e-12:
        return start
    t = ((point[0] - start[0]) * dx + (point[1] - start[1]) * dy) / length_sq
    t = max(0.0, min(1.0, t))
    return start[0] + dx * t, start[1] + dy * t


def horizontal_distance_xy(a: tuple[float, float], b: tuple[float, float]) -> float:

    return math.hypot(a[0] - b[0], a[1] - b[1])


def closest_point_on_polygon(
    point: tuple[float, float],
    polygon: list[tuple[float, float]],
) -> tuple[float, float]:
    """Compute closest point on polygon boundary to given point.

    If point is already inside polygon, returns the point directly.

    Args:
        point: Query point.
        polygon: List of polygon vertices.

    Returns:
        2D point on polygon closest to point."""
    if point_in_polygon(point, polygon):
        return point
    best_point = polygon[0]
    best_distance = float("inf")
    for i, start in enumerate(polygon):
        end = polygon[(i + 1) % len(polygon)]
        candidate = _closest_point_on_segment(point, start, end)
        distance = horizontal_distance_xy(point, candidate)
        if distance < best_distance:
            best_distance = distance
            best_point = candidate
    return best_point



def polygons_distance_and_closest_points(
    a_points: list[tuple[float, float]],
    b_points: list[tuple[float, float]],
) -> tuple[float, tuple[float, float], tuple[float, float]]:
    """Compute minimum distance between two 2D polygons and corresponding closest points.

    If the two polygons intersect or contain each other, distance is 0.

    Args:
        a_points: First polygon vertex list.
        b_points: Second polygon vertex list.

    Returns:
        (distance, point_on_a, point_on_b)."""
    for point in a_points:
        if point_in_polygon(point, b_points):
            return 0.0, point, point
    for point in b_points:
        if point_in_polygon(point, a_points):
            return 0.0, point, point
    for i, a in enumerate(a_points):
        a_next = a_points[(i + 1) % len(a_points)]
        for j, b in enumerate(b_points):
            b_next = b_points[(j + 1) % len(b_points)]
            if segments_intersect(a, a_next, b, b_next):
                return 0.0, a, a

    best = (float("inf"), a_points[0], b_points[0])
    for point in a_points:
        candidate = closest_point_on_polygon(point, b_points)
        distance = horizontal_distance_xy(point, candidate)
        if distance < best[0]:
            best = (distance, point, candidate)
    for point in b_points:
        candidate = closest_point_on_polygon(point, a_points)
        distance = horizontal_distance_xy(point, candidate)
        if distance < best[0]:
            best = (distance, candidate, point)
    return best


def closest_points_between_bboxes(a, b):
    """Compute two closest points between two bbox's XY projections.

    Args:
        a: First bbox.
        b: Second bbox.

    Returns:
        (point_on_a, point_on_b)."""
    _, point_a, point_b = polygons_distance_and_closest_points(bbox_xy_corners(a), bbox_xy_corners(b))
    return point_a, point_b


def samples_without_answers(samples):
    result = []
    for sample in samples:
        item = dict(sample)
        item.pop("answer", None)
        item.pop("reason", None)
        result.append(item)
    return result


@lru_cache(maxsize=5)
def load_scene_data(mesh_file_path, seg_file_path):

    # mesh_pcd = o3d.io.read_point_cloud(mesh_file_path)
    # mesh_points = np.asarray(mesh_pcd.points)
    # breakpoint()
    ply_data = plyfile.PlyData.read(mesh_file_path)
    mesh_points = np.vstack([ply_data['vertex']['x'], 
                                ply_data['vertex']['y'], 
                                ply_data['vertex']['z']]).T
    seg_data = load_json(seg_file_path)
    vertex_segment_ids = np.asarray(seg_data["segIndices"], dtype=np.int64)
    
    return mesh_points, vertex_segment_ids

@lru_cache(maxsize=150)
def find_target_pc(scene_id, object_id):
    '''
    Find the point cloud for a specific object in a scene.
    Returns the point cloud or None if not available.
    '''
    if DATASETS == "scannetpp":
        scan_dir = scene_scan_dir(scene_id)
        mesh_file = scan_dir / "scans" / "mesh_scene_aligned_0.05.ply"
        seg_file = scan_dir / "scans" / "segments.json"
        anno_file = scan_dir / "scans" / "segments_anno.json"

        mesh_points, vertex_segment_ids = load_scene_data(mesh_file, seg_file)
        if len(mesh_points) == 0:
            print(f"No mesh points found in {mesh_file}")
            return None

        if len(vertex_segment_ids) != len(mesh_points):
            print(
                f"segment count ({len(vertex_segment_ids)}) "
                f"!= mesh vertex count ({len(mesh_points)})"
            )
            return None

        anno_data = load_json(anno_file)
        seg_ids = []
        for group in anno_data["segGroups"]:
            if group.get("objectId") == object_id:
                seg_ids.extend(group["segments"])

        if not seg_ids:
            print(f"No target found in {scene_id}")
            return None

        target_mask = np.isin(vertex_segment_ids, np.asarray(seg_ids, dtype=np.int64))
        target_mesh = mesh_points[target_mask]
        if len(target_mesh) == 0:
            print(f"No target mesh points found in {scene_id}")
            return None

        sample_count = max(1, int(len(target_mesh) * SCANNETPP_FILTER_RATE))
        if sample_count < len(target_mesh):
            idx = np.random.choice(len(target_mesh), sample_count, replace=False)
            target_mesh = target_mesh[idx]
        return target_mesh if len(target_mesh) > 0 else None
    
    elif DATASETS == "scannet":
        scan_dir = scene_scan_dir(scene_id)
        pc_file = scan_dir / f"{scene_id}_vh_clean_2_aligned.ply"
        seg_file = scan_dir / f"{scene_id}_vh_clean_2.0.010000.segs.json"
        anno_file = scan_dir / f"{scene_id}.aggregation.json"

        pcd = o3d.io.read_point_cloud(str(pc_file))
        points = np.asarray(pcd.points)
        # breakpoint()
        if len(points) == 0:
            print(f"No points found in {pc_file}")
            return None

        seg_data = load_json(seg_file)
        vertex_segment_ids = np.asarray(seg_data["segIndices"], dtype=np.int64)
        if len(vertex_segment_ids) != len(points):
            print(
                f"segment count ({len(vertex_segment_ids)}) "
                f"!= vertex count ({len(points)})"
            )
            return None

        anno_data = load_json(anno_file)
        seg_ids = []
        for group in anno_data["segGroups"]:
            if group.get("objectId") == object_id:
                seg_ids.extend(group["segments"])

        if not seg_ids:
            print(f"No target found in {scene_id}")
            return None

        target_mask = np.isin(vertex_segment_ids, np.asarray(seg_ids, dtype=np.int64))
        target_points = points[target_mask]
        if len(target_points) == 0:
            print(f"No target points found in {scene_id}")
            return None

        return target_points if len(target_points) > 0 else None
    else:
        print(f"Unsupported dataset: {DATASETS}")
        return None

@lru_cache(maxsize=5)
def sample_from_floor(scene_id):
    '''
    Return voxel downsampled floor points from the mesh or point cloud of the scene.
    '''
    if DATASETS == "scannetpp":
        scan_dir = scene_scan_dir(scene_id)
        mesh_file = scan_dir / "scans" / "mesh_scene_aligned_0.05.ply"
        seg_file = scan_dir / "scans" / "segments.json"
        anno_file = scan_dir / "scans" / "segments_anno.json"

        mesh_points, vertex_segment_ids = load_scene_data(mesh_file, seg_file)

        if len(mesh_points) == 0:
            print(f"No mesh points found in {mesh_file}")
            return None

        if len(vertex_segment_ids) != len(mesh_points):
            print(
                f"segment count ({len(vertex_segment_ids)}) "
                f"!= mesh vertex count ({len(mesh_points)})"
            )
            return None

        anno_data = load_json(anno_file)
        floor_seg_ids = []
        for group in anno_data["segGroups"]:
            if group.get("label") == "floor":
                floor_seg_ids.extend(group["segments"])

        if not floor_seg_ids:
            print(f"No floor found in {scene_id}")
            return None

        floor_mask = np.isin(vertex_segment_ids, np.asarray(floor_seg_ids, dtype=np.int64))
        floor_mesh_points = mesh_points[floor_mask]
        if len(floor_mesh_points) == 0:
            print(f"No floor mesh points found in {scene_id}")
            return None

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(floor_mesh_points)
        pcd = pcd.voxel_down_sample(voxel_size=0.1)
        floor_points = np.asarray(pcd.points, dtype=float)
        return floor_points if len(floor_points) > 0 else None
    elif DATASETS == "scannet":
        scan_dir = scene_scan_dir(scene_id)
        pc_file = scan_dir / f"{scene_id}_vh_clean_2_aligned.ply"
        seg_file = scan_dir / f"{scene_id}_vh_clean_2.0.010000.segs.json"
        anno_file = scan_dir / f"{scene_id}.aggregation.json"

        pcd = o3d.io.read_point_cloud(str(pc_file))
        points = np.asarray(pcd.points)
        if len(points) == 0:
            print(f"No points found in {pc_file}")
            return None

        seg_data = load_json(seg_file)
        vertex_segment_ids = np.asarray(seg_data["segIndices"], dtype=np.int64)
        if len(vertex_segment_ids) != len(points):
            print(
                f"segment count ({len(vertex_segment_ids)}) "
                f"!= vertex count ({len(points)})"
            )
            return None

        anno_data = load_json(anno_file)
        floor_seg_ids = []
        for group in anno_data["segGroups"]:
            if group.get("label") == "floor":
                floor_seg_ids.extend(group["segments"])

        if not floor_seg_ids:
            print(f"No floor found in {scene_id}")
            return None

        floor_mask = np.isin(vertex_segment_ids, np.asarray(floor_seg_ids, dtype=np.int64))
        floor_points = points[floor_mask]
        if len(floor_points) == 0:
            print(f"No floor mesh points found in {scene_id}")
            return None

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(floor_points)
        pcd = pcd.voxel_down_sample(voxel_size=0.1)
        floor_points = np.asarray(pcd.points, dtype=float)
        return floor_points if len(floor_points) > 0 else None
    else:
        print(f"Unsupported dataset: {DATASETS}")
        return None


def agent_intersects_bbox(agent_pos, bbox_center, bbox_length, diameter=0.3, height=1.5):
    '''
    Check if the agent intersects with a bounding box.
    '''
    point = np.asarray(agent_pos, dtype=float)
    center = np.asarray(bbox_center, dtype=float)
    lengths = np.asarray(bbox_length, dtype=float)
    half = lengths / 2.0
    shell = float(diameter) / 2.0

    if abs(point[0] - center[0]) > half[0] + shell:
        return False
    if abs(point[1] - center[1]) > half[1] + shell:
        return False

    agent_min_z = point[2]
    agent_max_z = point[2] + float(height)
    bbox_min_z = center[2] - half[2]
    bbox_max_z = center[2] + half[2]
    return agent_max_z > bbox_min_z and bbox_max_z > agent_min_z


def load_collision_points(scene_id):
    '''
    Load downsampled points from the scene's point cloud for collision checking.
    '''
    if DATASETS == "scannetpp":
        file_path = scene_scan_dir(scene_id) / "scans" / "mesh_scene_aligned_0.05.ply"
    elif DATASETS == "scannet":
        file_path = scene_scan_dir(scene_id) / f"{scene_id}_vh_clean_2_aligned.ply"
    else:
        print(f"Unsupported dataset: {DATASETS}")
        return None, None
    pcd = o3d.io.read_point_cloud(str(file_path))
    points_np = np.asarray(pcd.points, dtype=float)
    if len(points_np) == 0:
        return None, None

    if DATASETS == "scannetpp":
        sample_count = max(1, int(len(points_np) * POINT_SAMPLE_RATIO * SCANNETPP_FILTER_RATE))
    else:
        sample_count = max(1, int(len(points_np) * POINT_SAMPLE_RATIO))


    if sample_count < len(points_np):
        idx = np.random.choice(len(points_np), sample_count, replace=False)
        points_np = points_np[idx]
    
    return points_np, cKDTree(points_np)


def cylinder_occupied(points_np, tree, query_point, diameter=0.3, height=1.5, threshold=50):
    '''
    check if agent is colliding with any points in the scene using a cylinder defined by the query_point, diameter, and height.
    '''

    if points_np is None or tree is None or diameter <= 0.0:
        return False

    query_point = np.asarray(query_point, dtype=float)
    radius = float(diameter) / 2.0
    query_center = query_point + np.array([0.0, 0.0, float(height) / 2.0])
    search_radius = np.sqrt(radius**2 + (float(height) / 2.0) ** 2)

    idx = tree.query_ball_point(query_center, search_radius)
    if len(idx) < threshold:
        return False

    candidates = points_np[idx]
    dx = candidates[:, 0] - query_point[0]
    dy = candidates[:, 1] - query_point[1]
    dz = candidates[:, 2] - query_point[2]

    inside = ((dx * dx + dy * dy <= radius * radius) & (dz >= 0) & (dz <= height))
    return int(np.count_nonzero(inside)) >= threshold


def has_line_of_sight_to_target(start_pos, target_pos, points_np, tree, agent_diameter, num_samples=20):
    '''
    Check if there's a clear line of sight from start_pos to target_pos.
    Samples points along the line and checks if any point cloud obstructs the view.
    '''
    start = np.array(start_pos, dtype=float)
    target = np.array(target_pos, dtype=float)
    start[2] = target[2]

    # Sample points along the line (excluding start and end points)
    for i in range(1, num_samples):
        t = i / num_samples
        sample_point = start + t * (target - start)
        if np.linalg.norm(target - sample_point) < agent_diameter / 2:
            continue

        # Query nearby points within a small radius
        check_radius = agent_diameter / 2
        indices = tree.query_ball_point(sample_point, check_radius)

        if len(indices) > 0:
            # If there are collision points near the line, it's obstructed
            nearby_points = points_np[indices]
            distances = np.linalg.norm(nearby_points - sample_point, axis=1)
            if np.any(distances < check_radius):
                return False

    return True


def closest_points_between_pc(scene_id, object_a, object_b):
    '''
    using object id to find the closest points between two objects in the scene.
    '''
    pc_a = find_target_pc(scene_id, object_a)
    pc_b = find_target_pc(scene_id, object_b)

    tree = cKDTree(pc_b)
    distances, indices = tree.query(pc_a)

    min_idx = np.argmin(distances)
    closest_point_a = pc_a[min_idx]
    closest_point_b = pc_b[indices[min_idx]]
    min_distance = distances[min_idx]
    gap_center = (closest_point_a + closest_point_b) / 2.0

    return  min_distance, closest_point_a, closest_point_b, gap_center


def look_at_yaw_pitch(agent_pos, target_xyz, eye_height: float = 1.2):
    """Return yaw/pitch that points from agent eye position to a 3D target.

    yaw is the horizontal azimuth in radians. pitch is the elevation angle in
    radians, positive when the target is above the agent eye.
    """
    origin_z = float(agent_pos[2]) + float(eye_height)
    dx = float(target_xyz[0]) - float(agent_pos[0])
    dy = float(target_xyz[1]) - float(agent_pos[1])
    dz = float(target_xyz[2]) - origin_z
    horizontal = math.hypot(dx, dy)
    if horizontal <= 1e-6 and abs(dz) <= 1e-6:
        return None
    yaw_rad = math.atan2(dy, dx) if horizontal > 1e-6 else 0.0
    pitch_rad = math.atan2(dz, max(horizontal, 1e-6))
    return yaw_rad, pitch_rad


def valid_position(scene_id, diameter=0.3, height=1.5):
    '''
    generate a valid position for the agent in the scene, sampling from the floor points.
    '''
    bboxes = load_json(scene_bbox_path(scene_id))
    bbox_list = []
    for bbox in bboxes:
        if bbox.get("class") == "floor":
            continue
        bbox_list.append({
            "bbox_center": np.array(bbox["bbox_center"], dtype=float),
            "bbox_length": np.array(bbox["bbox_length"], dtype=float),
        })

    if FLOOR_CACHE.get(scene_id) is None:
        FLOOR_CACHE[scene_id] = sample_from_floor(scene_id)

    floor_points = FLOOR_CACHE[scene_id]
    if floor_points is None:
        return None
    floor_points = floor_points.copy()
    np.random.shuffle(floor_points)

    points_np, tree = load_collision_points(scene_id)
    shell_diameter = float(diameter)

    for counter, floor_point in enumerate(floor_points):
        if counter >= MAX_RANDOM_TRIAL:
            break

        random_point = np.asarray(floor_point, dtype=float).copy()
        random_point[2] += DEFAULT_HEIGHT_OFFSET

        valid = True
        for bbox in bbox_list:
            if agent_intersects_bbox(random_point, bbox["bbox_center"], bbox["bbox_length"], diameter=shell_diameter, height=float(height)):
                valid = False
                break

        if valid and cylinder_occupied(points_np, tree, random_point, shell_diameter, height=float(height)):
            valid = False

        if valid:
            return tuple(float(v) for v in random_point[:3])

    return None


def find_closest_point_on_object(scene_id, object_id, agent_pos):
    '''
    Find the closest point on the target object's point cloud to the agent position.
    Returns (x, y) tuple of the closest point, or None if point cloud not available.
    '''
    object_points = find_target_pc(scene_id, object_id)

    if object_points is None or len(object_points) == 0:
        return None

    # Calculate 2D distances from agent position to all object points
    agent_xy = np.array([agent_pos[0], agent_pos[1]], dtype=float)
    object_xy = object_points[:, :2]  # Take only x, y coordinates

    distances = np.linalg.norm(object_xy - agent_xy, axis=1)
    closest_idx = np.argmin(distances)
    closest_point = object_points[closest_idx]

    return (float(closest_point[0]), float(closest_point[1]))


def valid_position_nearby_object(scene_id, target_object_id, diameter=0.3, height=1.5):
    '''
    Generate a valid position for the agent in the scene near the target object,
    sampling from floor points, check if target is within 3.0 unit (>1.5 units to increase diversity).
    Ensures line of sight to target without obstruction.
    '''
    bboxes = load_json(scene_bbox_path(scene_id))
    target_bbox = None
    bbox_list = []

    for bbox in bboxes:
        if bbox.get("class") == "floor":
            continue
        if bbox.get("object_id") == target_object_id:
            target_bbox = bbox
        bbox_list.append({
            "bbox_center": np.array(bbox["bbox_center"], dtype=float),
            "bbox_length": np.array(bbox["bbox_length"], dtype=float),
        })

    if target_bbox is None:
        print(f"Target object {target_object_id} not found in scene {scene_id}")
        return None

    target_center = np.array(target_bbox["bbox_center"], dtype=float)

    # Load floor points
    if FLOOR_CACHE.get(scene_id) is None:
        FLOOR_CACHE[scene_id] = sample_from_floor(scene_id)
    floor_points = FLOOR_CACHE[scene_id]

    if floor_points is None:
        return None

    floor_points = floor_points.copy()

    # Sort floor points by distance to target bbox center (2D distance)
    distances = np.linalg.norm(floor_points[:, :2] - target_center[:2], axis=1)
    mask = (distances > 0.5) & (distances <= 1.5)  # Exclude points within 3.0 units (>1.5 units) of the target
    floor_points = floor_points[mask]

    # Load collision points
    points_np, tree = load_collision_points(scene_id)
    shell_diameter = float(diameter)

    for counter, floor_point in enumerate(floor_points):
        if counter >= MAX_RANDOM_TRIAL:
            break

        random_point = np.asarray(floor_point, dtype=float).copy()
        random_point[2] += DEFAULT_HEIGHT_OFFSET

        # Check collision with bboxes
        valid = True
        for bbox in bbox_list:
            if agent_intersects_bbox(random_point, bbox["bbox_center"], bbox["bbox_length"], diameter=shell_diameter, height=float(height)):
                valid = False
                break

        if not valid:
            continue

        # Check cylinder occupation
        if cylinder_occupied(points_np, tree, random_point, shell_diameter, height=float(height)):
            continue

        target_point = find_closest_point_on_object(scene_id, target_object_id, random_point)
        target_point = (float(target_point[0]), float(target_point[1]), float(target_bbox["bbox_center"][2]) + target_bbox["bbox_length"][2] / 2)  # Use target's z from bbox center

        # Check line of sight to target object
        if not has_line_of_sight_to_target(random_point, target_point, points_np, tree, shell_diameter):
            continue

        return tuple(float(v) for v in random_point[:3])

    return None



def valid_position_far_range(scene_id, target_object_id, diameter=0.3, height=1.5):
    '''
    generate a valid position for the agent in the scene, sampling from the floor points.
    check if target is not within 3 unit
    '''
    bboxes = load_json(scene_bbox_path(scene_id))
    bbox_list = []
    target_bbox = None

    for bbox in bboxes:
        if bbox.get("class") == "floor":
            continue
        if bbox.get("object_id") == target_object_id:
            target_bbox = bbox
        bbox_list.append({
            "bbox_center": np.array(bbox["bbox_center"], dtype=float),
            "bbox_length": np.array(bbox["bbox_length"], dtype=float),
        })

    if target_bbox is None:
        print(f"Target object {target_object_id} not found in scene {scene_id}")
        return None

    target_center = np.array(target_bbox["bbox_center"], dtype=float)
    floor_points = None
    if FLOOR_CACHE.get(scene_id) is None:
        FLOOR_CACHE[scene_id] = sample_from_floor(scene_id)
    else:
        floor_points = FLOOR_CACHE[scene_id]
    if floor_points is None:
        return None
    floor_points = floor_points.copy()

    distances = np.linalg.norm(floor_points[:, :2] - target_center[:2], axis=1)
    mask = (distances > 1.5) & (distances <= 3.0)  # Exclude points within 3.0 units of the target
    floor_points = floor_points[mask]
    np.random.shuffle(floor_points)

    points_np, tree = load_collision_points(scene_id)
    shell_diameter = float(diameter)

    for counter, floor_point in enumerate(floor_points):
        if counter >= MAX_RANDOM_TRIAL:
            break

        random_point = np.asarray(floor_point, dtype=float).copy()
        random_point[2] += DEFAULT_HEIGHT_OFFSET

        valid = True
        for bbox in bbox_list:
            if agent_intersects_bbox(random_point, bbox["bbox_center"], bbox["bbox_length"], diameter=shell_diameter, height=float(height)):
                valid = False
                break

        if valid and cylinder_occupied(points_np, tree, random_point, shell_diameter, height=float(height)):
            valid = False

        target_point = find_closest_point_on_object(scene_id, target_object_id, random_point)
        target_point = (float(target_point[0]), float(target_point[1]), float(target_bbox["bbox_center"][2]) + target_bbox["bbox_length"][2] / 2)  # Use target's z from bbox center

        # Check line of sight to target object
        if not has_line_of_sight_to_target(random_point, target_point, points_np, tree, shell_diameter):
            continue

        if valid:
            return tuple(float(v) for v in random_point[:3])

    return None


def create_cylinder_mesh(center, radius, height, color=[1, 0, 0], resolution=20):
    '''
    Create a cylinder mesh for visualization.
    '''
    cylinder = o3d.geometry.TriangleMesh.create_cylinder(radius=radius, height=height, resolution=resolution)
    cylinder.translate([0, 0, height / 2])  # Move bottom to origin
    cylinder.translate(center)
    cylinder.paint_uniform_color(color)
    return cylinder


def create_bbox_lineset(bbox_center, bbox_length, color=[0, 1, 0]):
    '''
    Create a bounding box line set for visualization.
    '''
    corners = bbox_center_length_to_corners(bbox_center, bbox_length)
    corners = np.array(corners)

    # Define the 12 edges of the bounding box
    lines = [
        [0, 1], [1, 3], [3, 2], [2, 0],  # Bottom face
        [4, 5], [5, 7], [7, 6], [6, 4],  # Top face
        [0, 4], [1, 5], [2, 6], [3, 7],  # Vertical edges
    ]

    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(corners)
    line_set.lines = o3d.utility.Vector2iVector(lines)
    line_set.colors = o3d.utility.Vector3dVector([color for _ in range(len(lines))])

    return line_set


def visualize_valid_position(scene_id, diameter=0.3, height=1.5):
    '''
    Visualize the scene and a valid position found by valid_position().
    '''
    print(f"Finding valid position for scene {scene_id}...")
    valid_pos = valid_position(scene_id, diameter=diameter, height=height)

    if valid_pos is None:
        print("No valid position found!")
        return

    print(f"Valid position found: {valid_pos}")

    geometries = []
    if DATASETS == "scannetpp":
        pc_file = scene_scan_dir(scene_id) / "pc_scene_aligned.ply"
    elif DATASETS == "scannet":
        pc_file = scene_scan_dir(scene_id) / f"{scene_id}_vh_clean_2_aligned.ply"
    else:
        print(f"Unsupported dataset: {DATASETS}")
        return

    if pc_file.exists():
        pcd = o3d.io.read_point_cloud(str(pc_file))
        # Downsample for better visualization performance
        pcd = pcd.voxel_down_sample(voxel_size=0.05)
        geometries.append(pcd)
        print(f"Point cloud loaded: {len(pcd.points)} points")


    bboxes = load_json(scene_bbox_path(scene_id))
    for bbox in bboxes:
        if bbox.get("class") == "floor":
            continue
        bbox_center = np.array(bbox["bbox_center"], dtype=float)
        bbox_length = np.array(bbox["bbox_length"], dtype=float)
        bbox_lineset = create_bbox_lineset(bbox_center, bbox_length, color=[0, 1, 0])
        geometries.append(bbox_lineset)

    cylinder = create_cylinder_mesh(center=valid_pos, radius=diameter / 2, height=height, color=[1, 0, 0], resolution=30)
    geometries.append(cylinder)

    o3d.visualization.draw_geometries(
        geometries,
        window_name=f"Scene {scene_id} - Valid Position Visualization",
        width=1280,
        height=720,
        left=50,
        top=50
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--scene_id", type=str, default="scene0000_00")
    parser.add_argument("--diameter", type=float, default=0.3)
    parser.add_argument("--height", type=float, default=1.5)
    args = parser.parse_args()
    
    visualize_valid_position(args.scene_id, diameter=args.diameter, height=args.height)
