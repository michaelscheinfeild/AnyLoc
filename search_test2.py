"""Build the combined AnyLoc + RoMa/PnP flight report.

The script combines the previous DINO-GEM/CLIP retrieval CSV with the
AnyLoc-VLAD retrieval CSV, fuses the top-5 candidates, then runs RoMa and
normalized PnP for each fused candidate.
"""

import argparse
import os
import re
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
from rasterio.transform import Affine
from rasterio.windows import Window
from pyproj import CRS, Transformer


ANYLOC_ROOT = Path(__file__).resolve().parent
FLIGHTNOV_DIR = Path(r"C:\github\test2024\scripts\FlightNov")
if str(ANYLOC_ROOT) not in sys.path:
    sys.path.insert(0, str(ANYLOC_ROOT))
if str(FLIGHTNOV_DIR) not in sys.path:
    sys.path.insert(0, str(FLIGHTNOV_DIR))

import search_test as st
import match_frames_ortho as base
import match_frames_roma as roma


DEFAULT_DATA_ROOT = Path(
    r"E:\OneDrive - Israel Aerospace Industries"
    r"\flight_experiment_2026-11-27_11-13-08_214"
)
DEFAULT_SESSION = DEFAULT_DATA_ROOT / "datasets" / "session_050371_062970"
DEFAULT_OUTPUT_DIR = DEFAULT_SESSION / "AnyLoc"
DEFAULT_PREVIOUS_RESULTS = ANYLOC_ROOT / "Start" / "anyLoctest_results.csv"
DEFAULT_VLAD_RESULTS = DEFAULT_OUTPUT_DIR / "anyLoctest_vlad_results.csv"
DEFAULT_DTM = (
    DEFAULT_DATA_ROOT.parent
    / "dtmNasa"
    / "israel_utm_dtm.tif"
)
DEFAULT_CALIBRATION = Path(
    r"C:\github\test2024\jsonList\nav\lowFlights\generated"
    r"\fisheye_camera_calibration_3_sets_final_good.p"
)


@dataclass
class FusionResult:
    candidate: st.Candidate
    rank: int
    fusion_score: float
    method_count: int
    mean_similarity: float
    top1_similarity: float
    distance_m: float
    bearing_deg: float
    heading_offset_deg: float
    inside: bool


@dataclass
class PnpResult:
    status: str
    matches: int
    inliers: int
    gps_disagreement_m: float
    reprojection_median_px: float
    camera_east_m: float
    camera_north_m: float
    camera_points: np.ndarray
    ortho_points: np.ndarray
    inlier_mask: np.ndarray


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


def load_combined_results(previous_path: Path, vlad_path: Path) -> pd.DataFrame:
    previous = pd.read_csv(previous_path)
    vlad = pd.read_csv(vlad_path)
    required = {
        "query_id",
        "radius_km",
        "method",
        "label",
        "config_id",
        "rank",
        "similarity",
        "distance_m",
        "bearing_deg",
        "heading_offset_deg",
        "inside",
        "candidate_id",
        "candidate_lon",
        "candidate_lat",
    }
    for path, frame in ((previous_path, previous), (vlad_path, vlad)):
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"Missing columns in {path}: {sorted(missing)}")
    previous["source"] = "previous"
    vlad["source"] = "vlad"
    return pd.concat((previous, vlad), ignore_index=True)


def candidate_by_id(candidates: Sequence[st.Candidate]) -> Dict[str, st.Candidate]:
    result = {candidate.id: candidate for candidate in candidates}
    if len(result) != len(candidates):
        raise ValueError("Duplicate candidate IDs")
    return result


def fuse_results(
    combined: pd.DataFrame,
    candidates: Dict[str, st.Candidate],
    query_id: int,
    radius_km: float,
    top_k: int,
) -> List[FusionResult]:
    selected = combined[
        (combined["query_id"] == query_id)
        & (combined["radius_km"] == radius_km)
    ]
    if selected.empty:
        raise ValueError(f"No retrieval rows for frame {query_id}, radius {radius_km}")

    rrf_scores: Dict[str, float] = {}
    similarities: Dict[str, List[float]] = {}
    metadata: Dict[str, pd.Series] = {}
    method_counts: Dict[str, int] = {}
    for config_id, group in selected.groupby("config_id"):
        group = group.sort_values("rank")
        method_counts.setdefault(config_id, 1)
        for row in group.itertuples(index=False):
            candidate_id = str(row.candidate_id)
            rrf_scores[candidate_id] = rrf_scores.get(candidate_id, 0.0) + 1.0 / (
                60.0 + int(row.rank)
            )
            similarities.setdefault(candidate_id, []).append(float(row.similarity))
            metadata.setdefault(candidate_id, row)

    fused: List[FusionResult] = []
    for candidate_id, score in rrf_scores.items():
        candidate = candidates.get(candidate_id)
        if candidate is None:
            raise ValueError(f"Candidate not found in orthophoto grid: {candidate_id}")
        row = metadata[candidate_id]
        values = similarities[candidate_id]
        fused.append(
            FusionResult(
                candidate=candidate,
                rank=0,
                fusion_score=float(score),
                method_count=len(values),
                mean_similarity=float(np.mean(values)),
                top1_similarity=float(np.max(values)),
                distance_m=float(row.distance_m),
                bearing_deg=float(row.bearing_deg),
                heading_offset_deg=float(row.heading_offset_deg),
                inside=bool(row.inside),
            )
        )
    fused.sort(key=lambda item: item.fusion_score, reverse=True)
    for rank, item in enumerate(fused[:top_k], 1):
        item.rank = rank
    return fused[:top_k]


def make_world_points_local(
    points: np.ndarray,
    transform: Affine,
    src_crs: CRS,
    query_lon: float,
    query_lat: float,
    terrain: rasterio.io.DatasetReader,
) -> Tuple[np.ndarray, np.ndarray]:
    if len(points) == 0:
        return np.empty((0, 3)), np.empty(0, dtype=bool)
    px = points[:, 0] + 0.5
    py = points[:, 1] + 0.5
    x = transform.a * px + transform.b * py + transform.c
    y = transform.d * px + transform.e * py + transform.f
    local_crs = CRS.from_proj4(
        f"+proj=aeqd +lat_0={query_lat:.12f} "
        f"+lon_0={query_lon:.12f} +datum=WGS84 +units=m +no_defs"
    )
    to_local = Transformer.from_crs(src_crs, local_crs, always_xy=True)
    east, north = to_local.transform(x, y)
    to_dtm = Transformer.from_crs(local_crs, terrain.crs, always_xy=True)
    tx, ty = to_dtm.transform(east, north)
    samples = list(terrain.sample(zip(tx, ty), masked=True))
    if not samples:
        return np.empty((0, 3)), np.empty(0, dtype=bool)
    z = np.ma.concatenate(samples)
    valid = (
        ~np.ma.getmaskarray(z)
        & np.isfinite(np.ma.getdata(z))
        & np.isfinite(east)
        & np.isfinite(north)
    )
    world = np.column_stack((east, north, np.ma.getdata(z)))
    return world, valid


def run_pnp(
    query: st.QueryFrame,
    fusion_result: FusionResult,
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
) -> PnpResult:
    candidate = fusion_result.candidate
    tile = st.read_candidate(src, candidate, tile_size)
    rotated, _, _, sensor_from_rotated = roma.rotate_distorted_north(
        query.image,
        query.heading,
    )
    rotated_rgb = cv2.cvtColor(rotated, cv2.COLOR_BGR2RGB)
    camera_points, ortho_points = roma.match_images(
        model,
        prepare,
        mean,
        std,
        rotated_rgb,
        tile,
        seed,
    )
    keep = roma.in_bounds(camera_points, query.image.shape) & roma.in_bounds(
        ortho_points,
        tile.shape,
    )
    camera_points, ortho_points = camera_points[keep], ortho_points[keep]
    metadata = {
        "track_deg": query.heading,
        "latitude": query.lat,
        "longitude": query.lon,
    }
    rays, valid = roma.camera_rays(
        camera_points,
        "original",
        metadata,
        Affine.identity(),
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
    world, valid = make_world_points_local(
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
    return PnpResult(
        status=str(result["status"]),
        matches=int(result["matches"]),
        inliers=int(result["inliers"]),
        gps_disagreement_m=float(result["gps_disagreement_m"]),
        reprojection_median_px=float(result["reprojection_median_px"]),
        camera_east_m=float(result["camera_east_m"]),
        camera_north_m=float(result["camera_north_m"]),
        camera_points=camera_points,
        ortho_points=ortho_points,
        inlier_mask=inlier_mask,
    )


def local_crs(query: st.QueryFrame) -> CRS:
    return CRS.from_proj4(
        f"+proj=aeqd +lat_0={query.lat:.12f} "
        f"+lon_0={query.lon:.12f} +datum=WGS84 +units=m +no_defs"
    )


def candidate_contains_gps(
    src: rasterio.io.DatasetReader,
    candidate: st.Candidate,
    query: st.QueryFrame,
) -> bool:
    to_src = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
    x, y = to_src.transform(query.lon, query.lat)
    window = Window(candidate.col, candidate.row, candidate.width, candidate.height)
    left, bottom, right, top = rasterio.windows.bounds(window, src.transform)
    return left <= x <= right and bottom <= y <= top


def plot_local_map(
    ax: plt.Axes,
    src: rasterio.io.DatasetReader,
    query: st.QueryFrame,
    radius_m: float,
    results: Sequence[FusionResult],
) -> None:
    height = 700
    width = max(1, int(height * src.width / src.height))
    array = src.read([1, 2, 3], out_shape=(3, height, width))
    array = np.moveaxis(array, 0, -1)
    crs = local_crs(query)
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
        contains = candidate_contains_gps(src, candidate, query)
        color = "lime" if contains else "red"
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


def make_map_page(
    query: st.QueryFrame,
    src: rasterio.io.DatasetReader,
    radius_m: float,
    results: Sequence[FusionResult],
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 8))
    plot_local_map(ax, src, query, radius_m, results)
    ax.set_title(
        f"Frame {query.frame_id:06d} | {radius_m / 1000:g} km radius | fused top-5\n"
        "GPS-centered search: green tile contains GPS, red does not"
    )
    fig.tight_layout()
    return fig


def make_query_top5_page(
    query: st.QueryFrame,
    src: rasterio.io.DatasetReader,
    radius_m: float,
    results: Sequence[FusionResult],
    pnp_results: Dict[str, PnpResult],
    tile_size: int,
) -> plt.Figure:
    fig, axes = plt.subplots(1, 6, figsize=(18, 5))
    query_image = cv2.cvtColor(query.image, cv2.COLOR_BGR2RGB)
    axes[0].imshow(query_image)
    axes[0].set_title(f"Query frame {query.frame_id:06d}")
    axes[0].set_xticks([])
    axes[0].set_yticks([])

    for ax, result in zip(axes[1:], results):
        tile = st.read_candidate(src, result.candidate, tile_size)
        ax.imshow(tile)
        pnp = pnp_results[result.candidate.id]
        if len(pnp.ortho_points):
            colors = np.where(pnp.inlier_mask, "lime", "red")
            ax.scatter(
                pnp.ortho_points[:, 0],
                pnp.ortho_points[:, 1],
                c=colors,
                s=8,
                alpha=0.75,
            )
        border = (
            "lime"
            if candidate_contains_gps(src, result.candidate, query)
            else "red"
        )
        for spine in ax.spines.values():
            spine.set_edgecolor(border)
            spine.set_linewidth(4)
        discrepancy = (
            f"{pnp.gps_disagreement_m:.1f} m"
            if np.isfinite(pnp.gps_disagreement_m)
            else "n/a"
        )
        ax.set_title(
            f"#{result.rank} fusion {result.fusion_score:.4f}\n"
            f"dist {result.distance_m:.1f} m | PnP {pnp.status}\n"
            f"RoMa {pnp.matches} | GPS diff {discrepancy}",
            fontsize=9,
        )
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(
        f"Frame {query.frame_id:06d} | {radius_m / 1000:g} km | "
        "query + fused top-5 | green tile contains GPS"
    )
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    return fig


def make_summary_page(summary: pd.DataFrame, page_number: int) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(11.7, 8.3))
    ax.axis("off")
    ax.text(
        0,
        1,
        "AnyLoc + DINO-GEM + CLIP + RoMa/PnP report",
        fontsize=18,
        fontweight="bold",
        va="top",
    )
    ax.text(
        0,
        0.93,
        "PnP-GPS discrepancy is a consistency metric, not independent accuracy. "
        "The GPS-selected crop and fitted RoMa correspondences prevent a 100% accuracy claim.",
        fontsize=10,
        va="top",
    )
    columns = [
        "query_id",
        "radius_km",
        "top1_fusion",
        "top5_mean_fusion",
        "pnp_success_count",
        "pnp_success_rate",
        "pnp_median_gps_disagreement_m",
        "pnp_median_reprojection_px",
        "top5_gps_inside_count",
    ]
    table = summary[columns].round(4)
    ax.table(
        cellText=table.values,
        colLabels=columns,
        loc="lower left",
        colWidths=[0.10, 0.08, 0.14, 0.16, 0.13, 0.13, 0.16, 0.16, 0.14],
    )
    ax.set_title(f"Summary page {page_number}")
    fig.tight_layout()
    return fig


def write_report(
    output: Path,
    queries: Sequence[st.QueryFrame],
    src: rasterio.io.DatasetReader,
    radii_km: Sequence[float],
    fusion_results: Dict[Tuple[int, float], Sequence[FusionResult]],
    pnp_results: Dict[Tuple[int, float, str], PnpResult],
    summary: pd.DataFrame,
    tile_size: int,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(output) as pdf:
        page_size = 20
        for page_index, start in enumerate(range(0, len(summary), page_size), 1):
            fig = make_summary_page(summary.iloc[start : start + page_size], page_index)
            pdf.savefig(fig)
            plt.close(fig)

        for query in queries:
            for radius_km in radii_km:
                radius_m = radius_km * 1000.0
                results = fusion_results[(query.frame_id, radius_km)]
                pnp_by_candidate = {
                    result.candidate.id: pnp_results[
                        (query.frame_id, radius_km, result.candidate.id)
                    ]
                    for result in results
                }
                fig = make_map_page(query, src, radius_m, results)
                pdf.savefig(fig)
                plt.close(fig)
                fig = make_query_top5_page(
                    query,
                    src,
                    radius_m,
                    results,
                    pnp_by_candidate,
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
    parser.add_argument(
        "--previous-results",
        type=Path,
        default=DEFAULT_PREVIOUS_RESULTS,
    )
    parser.add_argument(
        "--vlad-results",
        type=Path,
        default=DEFAULT_VLAD_RESULTS,
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_DIR / "anyLoctest2.pdf",
    )
    parser.add_argument("--first-n", type=int, default=5)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--radii-km", nargs="+", default=["1,2"])
    parser.add_argument("--tile-size", type=int, default=512)
    parser.add_argument("--tile-overlap", type=float, default=0.25)
    return parser


def configure_proj() -> None:
    candidate = (
        Path(sys.prefix)
        / "Lib"
        / "site-packages"
        / "pyproj"
        / "proj_dir"
        / "share"
        / "proj"
    )
    if not (candidate / "proj.db").is_file():
        raise RuntimeError(f"Cannot locate PROJ data: {candidate}")
    os.environ["PROJ_DATA"] = str(candidate)
    os.environ["PROJ_LIB"] = str(candidate)
    base.configure_proj()


def main() -> None:
    args = build_parser().parse_args()
    args.radii_km = parse_csv_values(args.radii_km)
    if args.first_n <= 0 or args.top_k <= 0:
        raise ValueError("first-n and top-k must be positive")
    if args.tile_size <= 0:
        raise ValueError("tile-size must be positive")

    configure_proj()
    queries = st.load_queries(
        args.frames_dir,
        args.metadata,
        args.gps_csv,
        args.first_n,
    )
    combined = load_combined_results(args.previous_results, args.vlad_results)
    matrix, distortion, _ = base.load_calibration(args.calibration)
    region, _, theta_limit = base.calibration_region(matrix, distortion, (640, 512))
    model, prepare, mean, std = roma.load_roma()

    all_fusion: Dict[Tuple[int, float], Sequence[FusionResult]] = {}
    all_pnp: Dict[Tuple[int, float, str], PnpResult] = {}
    result_rows: List[Dict[str, object]] = []
    summary_rows: List[Dict[str, object]] = []

    with rasterio.open(args.ortho) as src, rasterio.open(args.dtm) as terrain:
        candidates = st.build_candidates(src, args.tile_size, args.tile_overlap)
        candidate_lookup = candidate_by_id(candidates)
        for query in queries:
            for radius_km in args.radii_km:
                fused = fuse_results(
                    combined,
                    candidate_lookup,
                    query.frame_id,
                    radius_km,
                    args.top_k,
                )
                all_fusion[(query.frame_id, radius_km)] = fused
                pnp_values: List[PnpResult] = []
                for result in fused:
                    seed = roma.SEED + query.frame_id + result.rank
                    pnp = run_pnp(
                        query,
                        result,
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
                    )
                    all_pnp[(query.frame_id, radius_km, result.candidate.id)] = pnp
                    pnp_values.append(pnp)
                    result_rows.append(
                        {
                            "query_id": query.frame_id,
                            "radius_km": radius_km,
                            "rank": result.rank,
                            "candidate_id": result.candidate.id,
                            "fusion_score": result.fusion_score,
                            "method_count": result.method_count,
                            "mean_similarity": result.mean_similarity,
                            "top1_similarity": result.top1_similarity,
                            "distance_m": result.distance_m,
                            "bearing_deg": result.bearing_deg,
                            "heading_offset_deg": result.heading_offset_deg,
                            "gps_inside_tile": candidate_contains_gps(
                                src,
                                result.candidate,
                                query,
                            ),
                            "roma_matches": pnp.matches,
                            "pnp_status": pnp.status,
                            "pnp_inliers": pnp.inliers,
                            "pnp_gps_disagreement_m": pnp.gps_disagreement_m,
                            "pnp_reprojection_median_px": pnp.reprojection_median_px,
                            "pnp_camera_east_m": pnp.camera_east_m,
                            "pnp_camera_north_m": pnp.camera_north_m,
                        }
                    )
                successful = [
                    pnp.gps_disagreement_m
                    for pnp in pnp_values
                    if pnp.status == "ok" and np.isfinite(pnp.gps_disagreement_m)
                ]
                reprojection = [
                    pnp.reprojection_median_px
                    for pnp in pnp_values
                    if pnp.status == "ok"
                    and np.isfinite(pnp.reprojection_median_px)
                ]
                summary_rows.append(
                    {
                        "query_id": query.frame_id,
                        "radius_km": radius_km,
                        "top1_fusion": fused[0].fusion_score,
                        "top5_mean_fusion": float(
                            np.mean([item.fusion_score for item in fused])
                        ),
                        "pnp_success_count": len(successful),
                        "pnp_success_rate": len(successful) / len(fused),
                        "pnp_median_gps_disagreement_m": (
                            float(np.median(successful)) if successful else np.nan
                        ),
                        "pnp_median_reprojection_px": (
                            float(np.median(reprojection)) if reprojection else np.nan
                        ),
                        "top5_gps_inside_count": sum(
                            candidate_contains_gps(src, item.candidate, query)
                            for item in fused
                        ),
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
            all_fusion,
            all_pnp,
            summary_df,
            args.tile_size,
        )
        print(f"Saved {output}")
        print(f"Saved {result_csv}")
        print(f"Saved {summary_csv}")


if __name__ == "__main__":
    main()
