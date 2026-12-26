"""Compare AnyLoc-VLAD top-5 candidates with the RADIO run.

The script uses the first 20 unique frame IDs from RADIO frames.csv, runs
AnyLoc-VLAD-DINOv2 aerial, and fuses each top-5 candidate using F-matrix
inliers, PnP RANSAC inliers, and candidate distance.


Task completed:

Created and ran search_test3.py using the first 20 unique frame IDs from the RADIO frames.csv and the AnyLoc-VLAD best configuration (dinov2_vitg14, layer 31, value facet, 32 clusters, aerial domain).

The fusion problem was removed by not combining DINO-GEM/CLIP methods. The new top-5 fusion is candidate-level only:

45% F-matrix RANSAC inlier ratio
45% PnP RANSAC inlier ratio
10% candidate-distance confidence
Outputs:

anyloc_radio_compare.pdf
anyloc_radio_compare_results.csv
anyloc_radio_compare_summary.csv
The PDF contains the high-resolution map pages, 1×6 query/top-5 pages, bar graph, and comparison table.

Fair 20-frame comparison (excluding RADIO rows with missing error values):

1 km: RADIO median 29.26 m, AnyLoc median 693.58 m; RADIO wins 14/19, AnyLoc wins 5/19.
2 km: RADIO median 228.92 m, AnyLoc median 1004.84 m; RADIO wins 12/18, AnyLoc wins 6/18.
The top-5 fusion selected a GPS-containing tile for 3/20 frames at 1 km and 4/20 at 2 km.

Conclusion: the revised candidate-level fusion fixes the reported cross-method fusion problem, but it does not currently improve over RADIO on this 20-frame test. AnyLoc performs better on a few frames, especially 50731 and 51091, but RADIO is better overall.

"""

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Circle, Rectangle
import numpy as np
import pandas as pd
import rasterio
import rasterio.warp
from rasterio.windows import Window
from pyproj import Transformer
import torch


ANYLOC_ROOT = Path(__file__).resolve().parent
if str(ANYLOC_ROOT) not in sys.path:
    sys.path.insert(0, str(ANYLOC_ROOT))

import search_test as st
import search_test2 as st2
import match_frames_ortho as base
import match_frames_roma as roma


DEFAULT_DATA_ROOT = Path(
    r"E:\OneDrive - Israel Aerospace Industries"
    r"\flight_experiment_2026-11-27_11-13-08_214"
)
DEFAULT_SESSION = DEFAULT_DATA_ROOT / "datasets" / "session_050371_062970"
DEFAULT_OUTPUT_DIR = DEFAULT_SESSION / "AnyLoc"
DEFAULT_RADIO_FRAMES = (
    DEFAULT_SESSION
    / "radio_roma_fusion_full_20261224_1913"
    / "frames.csv"
)
DEFAULT_CACHE_DIR = ANYLOC_ROOT / "cache"
DEFAULT_DTM = st2.DEFAULT_DTM
DEFAULT_CALIBRATION = st2.DEFAULT_CALIBRATION


@dataclass
class PnpResult:
    status: str
    matches: int
    f_matrix_inliers: int
    f_matrix_ratio: float
    pnp_inliers: int
    pnp_inlier_ratio: float
    gps_disagreement_m: float
    reprojection_median_px: float
    camera_east_m: float
    camera_north_m: float
    camera_points: np.ndarray
    ortho_points: np.ndarray
    inlier_mask: np.ndarray


@dataclass
class CandidateResult:
    candidate: st.Candidate
    rank: int
    similarity: float
    distance_m: float
    bearing_deg: float
    heading_offset_deg: float
    contains_gps: bool
    pnp: PnpResult
    fusion_score: float


def parse_csv_values(parts: Sequence[str]) -> List[float]:
    values = [
        float(item.strip())
        for text in parts
        for item in str(text).split(",")
        if item.strip()
    ]
    if not values:
        raise argparse.ArgumentTypeError("Expected a comma-separated list")
    return values


def load_radio_frame_ids(radio_frames: Path, first_n: int) -> List[int]:
    radio = pd.read_csv(radio_frames)
    if "frame_id" not in radio.columns:
        raise ValueError(f"Missing frame_id in {radio_frames}")
    frame_ids = radio.drop_duplicates("frame_id").head(first_n)["frame_id"]
    ids = [int(value) for value in frame_ids]
    if not ids:
        raise ValueError("No RADIO frame IDs found")
    return ids


def load_queries_by_ids(
    frames_dir: Path,
    metadata_path: Path,
    gps_path: Path,
    frame_ids: Sequence[int],
) -> List[st.QueryFrame]:
    metadata = pd.read_csv(metadata_path)
    gps = pd.read_csv(gps_path)
    required_metadata = {"frame_id", "unixtime[s]"}
    required_gps = {
        "timestamp[s]",
        "ecef_x[m]",
        "ecef_y[m]",
        "ecef_z[m]",
        "ecef_vx[m/s]",
        "ecef_vy[m/s]",
        "ecef_vz[m/s]",
        "fix_type",
    }
    if not required_metadata.issubset(metadata.columns):
        raise ValueError("Missing frame metadata columns")
    if not required_gps.issubset(gps.columns):
        raise ValueError("Missing GPS columns")

    metadata = metadata.set_index("frame_id").loc[list(frame_ids)].reset_index()
    gps_times = gps["timestamp[s]"].to_numpy(dtype=float)
    to_wgs84 = Transformer.from_crs(4978, 4979, always_xy=True)
    queries: List[st.QueryFrame] = []
    for _, row in metadata.iterrows():
        frame_id = int(row["frame_id"])
        timestamp = float(row["unixtime[s]"])
        position = int(np.searchsorted(gps_times, timestamp))
        indices = [position - 1, position]
        indices = [index for index in indices if 0 <= index < len(gps)]
        gps_index = min(indices, key=lambda index: abs(gps_times[index] - timestamp))
        gps_row = gps.iloc[gps_index]
        if abs(float(gps_row["timestamp[s]"]) - timestamp) > 0.101:
            raise ValueError(f"No close GPS row for frame {frame_id}")
        if int(gps_row["fix_type"]) != 3:
            raise ValueError(f"Frame {frame_id} does not have a 3D GPS fix")

        lon, lat, _ = to_wgs84.transform(
            float(gps_row["ecef_x[m]"]),
            float(gps_row["ecef_y[m]"]),
            float(gps_row["ecef_z[m]"]),
        )
        velocity = [
            float(gps_row["ecef_vx[m/s]"]),
            float(gps_row["ecef_vy[m/s]"]),
            float(gps_row["ecef_vz[m/s]"]),
        ]
        heading, speed = st.ground_track(float(lon), float(lat), velocity)
        image_path = frames_dir / f"{frame_id:06d}.png"
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Missing frame image: {image_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        queries.append(
            st.QueryFrame(
                frame_id=frame_id,
                timestamp=timestamp,
                lon=float(lon),
                lat=float(lat),
                heading=heading,
                speed_mps=speed,
                image_path=image_path,
                image=image,
            )
        )
    return queries


def rotate_ortho_to_frame(
    tile: np.ndarray,
    heading_deg: float,
    angle_sign: float,
) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int]]:
    """Rotate an orthophoto tile to the original frame orientation.

    The valid-mask bounding box removes the outer black background. The
    inverse affine matrix and crop offset map RoMa points back to the
    original candidate-tile coordinate system.
    """
    height, width = tile.shape[:2]
    center = ((width - 1) / 2.0, (height - 1) / 2.0)
    forward = cv2.getRotationMatrix2D(
        center,
        angle_sign * heading_deg,
        1.0,
    )
    rotated = cv2.warpAffine(
        tile,
        forward,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    valid_mask = cv2.warpAffine(
        np.ones((height, width), dtype=np.uint8),
        forward,
        (width, height),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    ys, xs = np.nonzero(valid_mask)
    if len(xs) == 0:
        raise ValueError("Orthophoto rotation produced no valid pixels")
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    cropped = rotated[y0:y1, x0:x1]
    inverse = cv2.invertAffineTransform(forward)
    return cropped, inverse, (x0, y0)


def map_rotated_ortho_points(
    points: np.ndarray,
    inverse: np.ndarray,
    crop_offset: Tuple[int, int],
) -> np.ndarray:
    if len(points) == 0:
        return np.empty((0, 2), dtype=np.float64)
    full_points = points + np.asarray(crop_offset, dtype=np.float64)
    return full_points @ inverse[:, :2].T + inverse[:, 2]


def run_pnp(
    query: st.QueryFrame,
    retrieval: st.RetrievalResult,
    src: rasterio.io.DatasetReader,
    terrain: rasterio.io.DatasetReader,
    model,
    prepare,
    mean,
    std,
    matrix: np.ndarray,
    distortion: np.ndarray,
    region: Tuple[float, float, float, float],
    theta_limit: float,
    tile_size: int,
    seed: int,
    rotation_mode: str,
    ortho_angle_sign: float,
) -> PnpResult:
    candidate = retrieval.candidate
    tile = st.read_candidate(src, candidate, tile_size)
    inverse = None
    crop_offset = (0, 0)
    if rotation_mode == "original":
        query_for_match = query.image
        match_tile = tile
        sensor_from_rotated = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    elif rotation_mode == "north-up":
        query_for_match, _, _, sensor_from_rotated = roma.rotate_distorted_north(
            query.image,
            query.heading,
        )
        match_tile = tile
    elif rotation_mode == "ortho-rotated":
        query_for_match = query.image
        match_tile, inverse, crop_offset = rotate_ortho_to_frame(
            tile,
            query.heading,
            ortho_angle_sign,
        )
        sensor_from_rotated = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    else:
        raise ValueError(f"Unknown rotation mode: {rotation_mode}")

    camera_points, ortho_points = roma.match_images(
        model,
        prepare,
        mean,
        std,
        query_for_match,
        match_tile,
        seed,
    )
    keep = roma.in_bounds(camera_points, query_for_match.shape) & roma.in_bounds(
        ortho_points,
        match_tile.shape,
    )
    camera_points, ortho_points = camera_points[keep], ortho_points[keep]
    matches = len(camera_points)
    fundamental, f_mask = cv2.findFundamentalMat(
        camera_points,
        ortho_points,
        cv2.FM_RANSAC,
        1.0,
        0.999,
    )
    if fundamental is None or f_mask is None:
        f_mask = np.zeros(matches, dtype=bool)
    else:
        f_mask = f_mask.ravel().astype(bool)
    camera_points, ortho_points = (
        camera_points[f_mask],
        ortho_points[f_mask],
    )
    if rotation_mode == "ortho-rotated":
        if inverse is None:
            raise RuntimeError("Missing orthophoto inverse affine transform")
        ortho_points = map_rotated_ortho_points(
            ortho_points,
            inverse,
            crop_offset,
        )
    metadata = {
        "track_deg": query.heading,
        "latitude": query.lat,
        "longitude": query.lon,
    }
    rays, valid = roma.camera_rays(
        camera_points,
        "original",
        metadata,
        None,
        matrix,
        distortion,
        region,
        theta_limit,
        sensor_from_rotated,
    )
    camera_points, ortho_points, rays = (
        camera_points[valid],
        ortho_points[valid],
        rays[valid],
    )
    window = Window(candidate.col, candidate.row, candidate.width, candidate.height)
    transform = rasterio.windows.transform(window, src.transform)
    world, valid = st2.make_world_points_local(
        ortho_points,
        transform,
        src.crs,
        query.lon,
        query.lat,
        terrain,
    )
    camera_points, ortho_points, rays, world = (
        camera_points[valid],
        ortho_points[valid],
        rays[valid],
        world[valid],
    )
    focal = float(np.sqrt(matrix[0, 0] * matrix[1, 1]))
    result, inlier_mask = roma.solve_normalized_pnp(world, rays, focal, seed)
    f_inliers = int(f_mask.sum())
    pnp_inliers = int(result["inliers"])
    return PnpResult(
        status=str(result["status"]),
        matches=matches,
        f_matrix_inliers=f_inliers,
        f_matrix_ratio=float(f_inliers / matches) if matches else 0.0,
        pnp_inliers=pnp_inliers,
        pnp_inlier_ratio=float(pnp_inliers / len(world)) if len(world) else 0.0,
        gps_disagreement_m=float(result["gps_disagreement_m"]),
        reprojection_median_px=float(result["reprojection_median_px"]),
        camera_east_m=float(result["camera_east_m"]),
        camera_north_m=float(result["camera_north_m"]),
        camera_points=camera_points,
        ortho_points=ortho_points,
        inlier_mask=inlier_mask,
    )


def fuse_top5(
    retrievals: Sequence[st.RetrievalResult],
    pnp_results: Sequence[PnpResult],
    src: rasterio.io.DatasetReader,
    query: st.QueryFrame,
) -> List[CandidateResult]:
    fused: List[CandidateResult] = []
    for rank, (retrieval, pnp) in enumerate(zip(retrievals, pnp_results), 1):
        distance_score = 1.0 / (1.0 + retrieval.distance_m / 100.0)
        score = (
            0.45 * pnp.f_matrix_ratio
            + 0.45 * pnp.pnp_inlier_ratio
            + 0.10 * distance_score
        )
        if pnp.status != "ok":
            score = 0.0
        fused.append(
            CandidateResult(
                candidate=retrieval.candidate,
                rank=rank,
                similarity=retrieval.similarity,
                distance_m=retrieval.distance_m,
                bearing_deg=retrieval.bearing_deg,
                heading_offset_deg=retrieval.heading_offset_deg,
                contains_gps=st2.candidate_contains_gps(
                    src,
                    retrieval.candidate,
                    query,
                ),
                pnp=pnp,
                fusion_score=float(score),
            )
        )
    fused.sort(key=lambda item: item.fusion_score, reverse=True)
    for rank, item in enumerate(fused, 1):
        item.rank = rank
    return fused


def plot_local_map(
    ax: plt.Axes,
    src: rasterio.io.DatasetReader,
    query: st.QueryFrame,
    radius_m: float,
    results: Sequence[CandidateResult],
) -> None:
    height = 1600
    width = max(1, int(height * src.width / src.height))
    array = src.read([1, 2, 3], out_shape=(3, height, width))
    array = np.moveaxis(array, 0, -1)
    crs = st2.local_crs(query)
    west, south, east, north = rasterio.warp.transform_bounds(
        src.crs,
        crs,
        *src.bounds,
    )
    ax.imshow(
        array,
        extent=(west, east, south, north),
        origin="upper",
    )
    ax.add_patch(
        Circle(
            (0, 0),
            radius_m,
            fill=False,
            edgecolor="cyan",
            linewidth=2.5,
        )
    )
    ax.scatter(0, 0, marker="*", s=180, c="yellow", edgecolor="black")
    ax.annotate("GPS", (0, 0), xytext=(5, 5), textcoords="offset points")
    for result in results:
        candidate = result.candidate
        window = Window(
            candidate.col,
            candidate.row,
            candidate.width,
            candidate.height,
        )
        bounds = rasterio.windows.bounds(window, src.transform)
        west, south, east, north = rasterio.warp.transform_bounds(
            src.crs,
            crs,
            *bounds,
        )
        color = "lime" if result.contains_gps else "red"
        ax.add_patch(
            Rectangle(
                (west, south),
                east - west,
                north - south,
                fill=False,
                edgecolor=color,
                linewidth=2.5,
            )
        )
        center_x = (west + east) / 2.0
        center_y = (south + north) / 2.0
        ax.annotate(
            str(result.rank),
            (center_x, center_y),
            ha="center",
            va="center",
            color="white",
            fontsize=9,
            fontweight="bold",
            bbox={"facecolor": "black", "alpha": 0.8, "pad": 2},
        )
    ax.set_xlim(-radius_m * 1.15, radius_m * 1.15)
    ax.set_ylim(-radius_m * 1.15, radius_m * 1.15)
    ax.set_xlabel("East from GPS (m)")
    ax.set_ylabel("North from GPS (m)")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.25)


def make_error_comparison(summary: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(2, 1, figsize=(15, 9), sharex=True)
    for ax, radius_km in zip(axes, (1.0, 2.0)):
        subset = summary[summary["radius_km"] == radius_km]
        x = np.arange(len(subset))
        width = 0.38
        ax.bar(
            x - width / 2,
            subset["radio_error_m"],
            width,
            label="RADIO",
            color="steelblue",
        )
        ax.bar(
            x + width / 2,
            subset["anyloc_error_m"],
            width,
            label="AnyLoc-VLAD",
            color="darkorange",
        )
        ax.set_ylabel("PnP-GPS discrepancy [m]")
        ax.set_title(f"{radius_km:g} km")
        ax.set_xticks(x)
        ax.set_xticklabels(subset["frame_id"].astype(str), rotation=45)
        ax.grid(True, axis="y", alpha=0.25)
        ax.legend()
    axes[-1].set_xlabel("Frame ID")
    fig.suptitle("RADIO vs AnyLoc-VLAD after PnP RANSAC")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return fig


def make_summary_page(summary: pd.DataFrame, page_number: int) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(11.7, 8.3))
    ax.axis("off")
    ax.text(
        0,
        1,
        "AnyLoc-VLAD vs RADIO: 20-frame comparison",
        fontsize=18,
        fontweight="bold",
        va="top",
    )
    ax.text(
        0,
        0.93,
        "AnyLoc fusion: 45% F-matrix inlier ratio + 45% PnP RANSAC inlier "
        "ratio + 10% distance confidence. PnP-GPS discrepancy is a consistency "
        "metric, not independent accuracy.",
        fontsize=10,
        va="top",
    )
    columns = [
        "frame_id",
        "radius_km",
        "radio_error_m",
        "anyloc_error_m",
        "delta_m",
        "winner",
        "selected_contains_gps",
        "f_matrix_ratio",
        "pnp_inlier_ratio",
    ]
    table = summary[columns].round(4)
    ax.table(
        cellText=table.values,
        colLabels=columns,
        loc="lower left",
        colWidths=[
            0.10,
            0.08,
            0.13,
            0.13,
            0.10,
            0.12,
            0.14,
            0.12,
            0.12,
        ],
    )
    ax.set_title(f"Comparison table (page {page_number})")
    fig.tight_layout()
    return fig


def make_map_page(
    query: st.QueryFrame,
    src: rasterio.io.DatasetReader,
    radius_m: float,
    results: Sequence[CandidateResult],
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(12, 9))
    plot_local_map(ax, src, query, radius_m, results)
    ax.set_title(
        f"Frame {query.frame_id:06d} | {radius_m / 1000:g} km | "
        "AnyLoc-VLAD top-5 F/PnP fusion"
    )
    fig.tight_layout()
    return fig


def make_top5_page(
    query: st.QueryFrame,
    src: rasterio.io.DatasetReader,
    radius_m: float,
    results: Sequence[CandidateResult],
    tile_size: int,
) -> plt.Figure:
    fig, axes = plt.subplots(1, 6, figsize=(18, 5))
    axes[0].imshow(query.image)
    axes[0].set_title(f"Query frame {query.frame_id:06d}")
    axes[0].set_xticks([])
    axes[0].set_yticks([])
    for ax, result in zip(axes[1:], results):
        tile = st.read_candidate(src, result.candidate, tile_size)
        ax.imshow(tile)
        colors = np.where(result.pnp.inlier_mask, "lime", "red")
        if len(result.pnp.ortho_points):
            ax.scatter(
                result.pnp.ortho_points[:, 0],
                result.pnp.ortho_points[:, 1],
                c=colors,
                s=8,
                alpha=0.75,
            )
        border = "lime" if result.contains_gps else "red"
        for spine in ax.spines.values():
            spine.set_edgecolor(border)
            spine.set_linewidth(4)
        discrepancy = (
            f"{result.pnp.gps_disagreement_m:.1f} m"
            if np.isfinite(result.pnp.gps_disagreement_m)
            else "n/a"
        )
        ax.set_title(
            f"#{result.rank} fusion {result.fusion_score:.4f}\n"
            f"F {result.pnp.f_matrix_ratio:.3f} | PnP "
            f"{result.pnp.pnp_inlier_ratio:.3f}\n"
            f"dist {result.distance_m:.1f} m | GPS diff {discrepancy}",
            fontsize=9,
        )
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(
        f"Frame {query.frame_id:06d} | {radius_m / 1000:g} km | "
        "query + AnyLoc-VLAD fused top-5"
    )
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    return fig


def write_report(
    output: Path,
    queries: Sequence[st.QueryFrame],
    src: rasterio.io.DatasetReader,
    radii_km: Sequence[float],
    summary: pd.DataFrame,
    fused_results: Dict[Tuple[int, float], Sequence[CandidateResult]],
    tile_size: int,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(output) as pdf:
        for page_index, start in enumerate(range(0, len(summary), 20), 1):
            fig = make_summary_page(summary.iloc[start : start + 20], page_index)
            pdf.savefig(fig)
            plt.close(fig)
        fig = make_error_comparison(summary)
        pdf.savefig(fig)
        plt.close(fig)
        for query in queries:
            for radius_km in radii_km:
                radius_m = radius_km * 1000.0
                results = fused_results[(query.frame_id, radius_km)]
                fig = make_map_page(query, src, radius_m, results)
                pdf.savefig(fig)
                plt.close(fig)
                fig = make_top5_page(
                    query,
                    src,
                    radius_m,
                    results,
                    tile_size,
                )
                pdf.savefig(fig)
                plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames-dir", type=Path, default=DEFAULT_SESSION / "frames")
    parser.add_argument(
        "--metadata",
        type=Path,
        default=DEFAULT_SESSION / "frames_metadata.csv",
    )
    parser.add_argument("--gps-csv", type=Path, default=DEFAULT_DATA_ROOT / "gps.csv")
    parser.add_argument(
        "--ortho",
        type=Path,
        default=DEFAULT_SESSION / "ortho" / "050371_062970.tif",
    )
    parser.add_argument("--dtm", type=Path, default=DEFAULT_DTM)
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION)
    parser.add_argument("--radio-frames", type=Path, default=DEFAULT_RADIO_FRAMES)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_DIR / "anyloc_radio_compare.pdf",
    )
    parser.add_argument("--first-n", type=int, default=20)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--radii-km", nargs="+", default=["1,2"])
    parser.add_argument("--tile-size", type=int, default=512)
    parser.add_argument("--tile-overlap", type=float, default=0.25)
    parser.add_argument("--max-img-size", type=int, default=1024)
    parser.add_argument(
        "--rotation-mode",
        choices=["original", "north-up", "ortho-rotated"],
        default="north-up",
    )
    parser.add_argument(
        "--ortho-angle-sign",
        type=float,
        choices=[-1.0, 1.0],
        default=-1.0,
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.radii_km = parse_csv_values(args.radii_km)
    if args.first_n <= 0 or args.top_k <= 0:
        raise ValueError("first-n and top-k must be positive")

    st2.configure_proj()
    frame_ids = load_radio_frame_ids(args.radio_frames, args.first_n)
    queries = load_queries_by_ids(
        args.frames_dir,
        args.metadata,
        args.gps_csv,
        frame_ids,
    )
    radio = pd.read_csv(args.radio_frames)
    radio = radio[
        radio["frame_id"].isin(frame_ids)
        & radio["radius_km"].isin(args.radii_km)
    ]
    if radio.empty:
        raise ValueError("No RADIO rows for selected frames/radii")

    config = st.build_method_configs(["dino_vlad"], False)[0]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runtime = st.runtime_for_config(
        config,
        device,
        args.cache_dir,
        False,
        args.max_img_size,
    )
    matrix, distortion, size = base.load_calibration(args.calibration)
    region, _, theta_limit = base.calibration_region(matrix, distortion, size)
    model, prepare, mean, std = roma.load_roma()

    all_fused: Dict[Tuple[int, float], Sequence[CandidateResult]] = {}
    result_rows: List[Dict[str, object]] = []
    summary_rows: List[Dict[str, object]] = []

    with rasterio.open(args.ortho) as src, rasterio.open(args.dtm) as terrain:
        candidates = st.build_candidates(src, args.tile_size, args.tile_overlap)
        for query in queries:
            for radius_km in args.radii_km:
                search_candidates = st.filter_candidates(
                    query,
                    candidates,
                    radius_km * 1000.0,
                    10.0,
                    [-10.0, 0.0, 10.0],
                )
                retrievals = st.retrieve(
                    runtime,
                    query,
                    search_candidates,
                    src,
                    args.tile_size,
                    args.top_k,
                )
                pnp_results = []
                for rank, retrieval in enumerate(retrievals, 1):
                    seed = roma.SEED + query.frame_id + rank
                    pnp_results.append(
                        run_pnp(
                            query,
                            retrieval,
                            src,
                            terrain,
                            model,
                            prepare,
                            mean,
                            std,
                            matrix,
                            distortion,
                            region,
                            theta_limit,
                            args.tile_size,
                            seed,
                            args.rotation_mode,
                            args.ortho_angle_sign,
                        )
                    )
                fused = fuse_top5(retrievals, pnp_results, src, query)
                all_fused[(query.frame_id, radius_km)] = fused
                selected = fused[0]
                radio_row = radio[
                    (radio["frame_id"] == query.frame_id)
                    & (radio["radius_km"] == radius_km)
                ].iloc[0]
                radio_error = float(radio_row["selected_pnp_gps_discrepancy_m"])
                anyloc_error = float(selected.pnp.gps_disagreement_m)
                delta = anyloc_error - radio_error
                winner = "RADIO" if radio_error <= anyloc_error else "AnyLoc"
                summary_rows.append(
                    {
                        "frame_id": query.frame_id,
                        "radius_km": radius_km,
                        "radio_error_m": radio_error,
                        "anyloc_error_m": anyloc_error,
                        "delta_m": delta,
                        "winner": winner,
                        "selected_contains_gps": selected.contains_gps,
                        "f_matrix_ratio": selected.pnp.f_matrix_ratio,
                        "pnp_inlier_ratio": selected.pnp.pnp_inlier_ratio,
                    }
                )
                for result in fused:
                    result_rows.append(
                        {
                            "frame_id": query.frame_id,
                            "radius_km": radius_km,
                            "rank": result.rank,
                            "candidate_id": result.candidate.id,
                            "similarity": result.similarity,
                            "distance_m": result.distance_m,
                            "contains_gps": result.contains_gps,
                            "f_matrix_inliers": result.pnp.f_matrix_inliers,
                            "f_matrix_ratio": result.pnp.f_matrix_ratio,
                            "pnp_inliers": result.pnp.pnp_inliers,
                            "pnp_inlier_ratio": result.pnp.pnp_inlier_ratio,
                            "pnp_status": result.pnp.status,
                            "pnp_gps_disagreement_m": result.pnp.gps_disagreement_m,
                            "pnp_reprojection_median_px": result.pnp.reprojection_median_px,
                            "fusion_score": result.fusion_score,
                        }
                    )

        summary_df = pd.DataFrame(summary_rows)
        result_df = pd.DataFrame(result_rows)
        output = args.output.resolve()
        result_csv = output.with_name(output.stem + "_results.csv")
        summary_csv = output.with_name(output.stem + "_summary.csv")
        result_df.to_csv(result_csv, index=False, float_format="%.8f")
        summary_df.to_csv(summary_csv, index=False, float_format="%.8f")
        write_report(
            output,
            queries,
            src,
            args.radii_km,
            summary_df,
            all_fused,
            args.tile_size,
        )
        print(f"Saved {output}")
        print(f"Saved {result_csv}")
        print(f"Saved {summary_csv}")


if __name__ == "__main__":
    main()
