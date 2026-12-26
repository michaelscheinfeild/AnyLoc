"""Compare AnyLoc/DINO/CLIP retrievals for the first flight frames.

The script searches only a GPS/heading-constrained region of the orthophoto.
It writes anyLoctest.pdf plus CSV result/summary tables.

Task completed:

Created search_test.py for the requested Windows-native comparison workflow.

It uses the first 5 frames, nearest GPS rows from gps.csv, and the orthophoto. It searches only 1 km and 2 km heading-constrained regions using heading offsets -10°, 0°, +10°, ranks top-5 candidates by cosine similarity, marks green/red region borders, plots the GPS/map, and writes anyLoctest.pdf plus result and summary CSVs. It supports AnyLoc-VLAD-DINOv2, DINO-GEM, and CLIP, with --sweep for parameter comparisons.

Validated with syntax compilation, a real-data dry run, and successful one-frame GPU smoke tests for DINO-GEM and CLIP. AnyLoc-VLAD requires an existing AnyLoc cache; the demo cache download link currently returns 404 FILE NOT FOUND, so cache downloading is disabled by default. Point --cache-dir to an existing cache directory when available.

Immediate run without the AnyLoc cache:
micromamba run -n anyLocEnv python C:\github\AnyLoc\search_test.py --first-n 5 --radii-km 1,2 --methods dino_gem,clip --sweep --output C:\github\AnyLoc\anyLoctest.pdf

The full five-frame sweep now completes successfully. I changed the sweep’s second CLIP preset from invalid ViT-B-16 + laion2b_s34b_b79k to supported ViT-B-16 + openai.


To enable dino_vlad, place the existing cache at this exact path:
C:\github\AnyLoc\cache\vocabulary\dinov2_vitg14\l31_value_c32\aerial\c_centers.pt
"""

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
import rasterio
import rasterio.warp
from pyproj import Geod, Transformer
from rasterio.windows import Window
from PIL import Image
import torch
from torch.nn import functional as F
from torchvision import transforms as tvf
from torchvision.transforms import functional as T


ANYLOC_ROOT = Path(__file__).resolve().parent
DEMO_DIR = ANYLOC_ROOT / "demo"
if str(ANYLOC_ROOT) not in sys.path:
    sys.path.insert(0, str(ANYLOC_ROOT))
if str(DEMO_DIR) not in sys.path:
    sys.path.insert(0, str(DEMO_DIR))

DEFAULT_DATA_ROOT = Path(
    r"E:\OneDrive - Israel Aerospace Industries"
    r"\flight_experiment_2026-11-27_11-13-08_214"
)
DEFAULT_SESSION = DEFAULT_DATA_ROOT / "datasets" / "session_050371_062970"


@dataclass
class QueryFrame:
    frame_id: int
    timestamp: float
    lon: float
    lat: float
    heading: float
    speed_mps: float
    image_path: Path
    image: np.ndarray


@dataclass
class Candidate:
    row: int
    col: int
    width: int
    height: int
    lon: float
    lat: float

    @property
    def id(self) -> str:
        return f"r{self.row}_c{self.col}"


@dataclass
class SearchCandidate:
    candidate: Candidate
    distance_m: float
    bearing_deg: float
    heading_offset_deg: float
    heading_label: str
    inside: bool


@dataclass
class RetrievalResult:
    candidate: Candidate
    similarity: float
    distance_m: float
    bearing_deg: float
    heading_offset_deg: float
    heading_label: str
    inside: bool


@dataclass
class MethodConfig:
    method: str
    label: str
    params: Dict[str, object]

    @property
    def config_id(self) -> str:
        values = [self.method]
        values.extend(str(value) for value in self.params.values())
        return "_".join(
            "".join(ch if ch.isalnum() else "_" for ch in value)
            for value in values
        )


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


def parse_method_values(parts: Sequence[str]) -> List[str]:
    values = [
        item.strip()
        for text in parts
        for item in str(text).split(",")
        if item.strip()
    ]
    allowed = {"dino_vlad", "dino_gem", "clip"}
    unknown = set(values) - allowed
    if unknown:
        raise argparse.ArgumentTypeError(f"Unknown methods: {sorted(unknown)}")
    return values


def angular_difference(first: float, second: float) -> float:
    return abs((first - second + 180.0) % 360.0 - 180.0)


def ground_track(lon: float, lat: float, velocity: Sequence[float]) -> Tuple[float, float]:
    longitude = math.radians(lon)
    latitude = math.radians(lat)
    vx, vy, vz = velocity
    east = -math.sin(longitude) * vx + math.cos(longitude) * vy
    north = (
        -math.sin(latitude) * math.cos(longitude) * vx
        - math.sin(latitude) * math.sin(longitude) * vy
        + math.cos(latitude) * vz
    )
    return math.degrees(math.atan2(east, north)) % 360.0, math.hypot(east, north)


def load_queries(
    frames_dir: Path,
    metadata_path: Path,
    gps_path: Path,
    first_n: int,
) -> List[QueryFrame]:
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
        raise ValueError(f"Missing metadata columns: {required_metadata - set(metadata.columns)}")
    if not required_gps.issubset(gps.columns):
        raise ValueError(f"Missing GPS columns: {required_gps - set(gps.columns)}")

    metadata = metadata.sort_values("frame_id").head(first_n).copy()
    gps_times = gps["timestamp[s]"].to_numpy(dtype=float)
    to_wgs84 = Transformer.from_crs(4978, 4979, always_xy=True)
    queries: List[QueryFrame] = []
    for _, row in metadata.iterrows():
        frame_id = int(row["frame_id"])
        timestamp = float(row["unixtime[s]"])
        position = int(np.searchsorted(gps_times, timestamp))
        candidates = [position - 1, position]
        candidates = [index for index in candidates if 0 <= index < len(gps)]
        if not candidates:
            raise ValueError(f"No GPS row for frame {frame_id}")
        gps_index = min(candidates, key=lambda index: abs(gps_times[index] - timestamp))
        gps_row = gps.iloc[gps_index]
        dt = abs(float(gps_row["timestamp[s]"]) - timestamp)
        if dt > 0.101:
            raise ValueError(f"Frame {frame_id} is {dt:.3f}s from nearest GPS row")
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
        heading, speed = ground_track(float(lon), float(lat), velocity)
        image_path = frames_dir / f"{frame_id:06d}.png"
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Missing frame image: {image_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        queries.append(
            QueryFrame(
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
    if not queries:
        raise ValueError("No query frames selected")
    return queries


def build_candidates(
    src: rasterio.io.DatasetReader,
    tile_size: int,
    overlap: float,
) -> List[Candidate]:
    if not 0 <= overlap < 1:
        raise ValueError("tile overlap must be in [0, 1)")
    if src.crs is None:
        raise ValueError("Orthophoto has no CRS")
    step = max(1, int(tile_size * (1.0 - overlap)))
    to_wgs84 = Transformer.from_crs(src.crs, 4326, always_xy=True)
    candidates: List[Candidate] = []
    for row in range(0, src.height, step):
        height = min(tile_size, src.height - row)
        for col in range(0, src.width, step):
            width = min(tile_size, src.width - col)
            window = Window(col, row, width, height)
            left, bottom, right, top = rasterio.windows.bounds(window, src.transform)
            lon, lat = to_wgs84.transform((left + right) / 2.0, (bottom + top) / 2.0)
            candidates.append(
                Candidate(
                    row=row,
                    col=col,
                    width=width,
                    height=height,
                    lon=float(lon),
                    lat=float(lat),
                )
            )
    return candidates


def read_candidate(
    src: rasterio.io.DatasetReader,
    candidate: Candidate,
    output_size: int,
) -> np.ndarray:
    indexes = [1, 2, 3] if src.count >= 3 else [1]
    array = src.read(
        indexes,
        window=Window(candidate.col, candidate.row, candidate.width, candidate.height),
        boundless=True,
        fill_value=0,
    )
    array = np.moveaxis(array, 0, -1)
    if array.shape[-1] == 1:
        array = np.repeat(array, 3, axis=-1)
    return cv2.resize(
        array,
        (output_size, output_size),
        interpolation=cv2.INTER_AREA,
    )


def filter_candidates(
    query: QueryFrame,
    candidates: Iterable[Candidate],
    radius_m: float,
    heading_tolerance_deg: float,
    heading_offsets_deg: Sequence[float],
) -> List[SearchCandidate]:
    geod = Geod(ellps="WGS84")
    selected: List[SearchCandidate] = []
    for candidate in candidates:
        _, _, distance = geod.inv(query.lon, query.lat, candidate.lon, candidate.lat)
        azimuth, _, _ = geod.inv(query.lon, query.lat, candidate.lon, candidate.lat)
        bearing = azimuth % 360.0
        differences = [
            angular_difference(bearing, query.heading + offset)
            for offset in heading_offsets_deg
        ]
        nearest = int(np.argmin(differences))
        offset = float(heading_offsets_deg[nearest])
        inside = distance <= radius_m and differences[nearest] <= heading_tolerance_deg
        if inside:
            selected.append(
                SearchCandidate(
                    candidate=candidate,
                    distance_m=float(distance),
                    bearing_deg=float(bearing),
                    heading_offset_deg=offset,
                    heading_label=f"{offset:+.0f} deg",
                    inside=True,
                )
            )
    return selected


def ensure_vlad_cache(cache_root: Path, download_cache: bool) -> None:
    if (cache_root / "vocabulary").is_dir():
        return
    if not download_cache:
        raise FileNotFoundError(
            f"AnyLoc cache not found at {cache_root}. "
            "Re-run with --download-cache."
        )
    from onedrivedownloader import download
    from utilities import od_down_links

    cache_zip = cache_root.parent / "cache.zip"
    download(
        od_down_links["cache"],
        filename=str(cache_zip),
        unzip=True,
        unzip_path=str(cache_root.parent),
    )
    if cache_zip.exists():
        cache_zip.unlink()
    if not (cache_root / "vocabulary").is_dir():
        raise FileNotFoundError(f"Cache download did not create {cache_root}")


class DinoVladRuntime:
    def __init__(
        self,
        config: MethodConfig,
        device: torch.device,
        cache_root: Path,
        download_cache: bool,
        max_img_size: int,
    ) -> None:
        ensure_vlad_cache(cache_root, download_cache)
        from utilities import DinoV2ExtractFeatures, VLAD

        model = str(config.params["model"])
        layer = int(config.params["layer"])
        facet = str(config.params["facet"])
        clusters = int(config.params["clusters"])
        domain = str(config.params["domain"])
        cache_dir = (
            cache_root
            / "vocabulary"
            / model
            / f"l{layer}_{facet}_c{clusters}"
            / domain
        )
        centers_file = cache_dir / "c_centers.pt"
        if not centers_file.is_file():
            raise FileNotFoundError(f"Missing AnyLoc vocabulary: {centers_file}")

        self.device = device
        self.max_img_size = max_img_size
        self.extractor = DinoV2ExtractFeatures(
            model,
            layer,
            facet,
            device=str(device),
        )
        self.vlad = VLAD(clusters, desc_dim=None, cache_dir=str(cache_dir))
        self.vlad.fit(None)
        self.base_tf = tvf.Compose(
            [
                tvf.ToTensor(),
                tvf.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )

    @torch.inference_mode()
    def extract(self, image: np.ndarray) -> np.ndarray:
        pil_image = Image.fromarray(image).convert("RGB")
        image_tensor = self.base_tf(pil_image).to(self.device)
        if max(image_tensor.shape[-2:]) > self.max_img_size:
            height, width = image_tensor.shape[-2:]
            if height >= width:
                width = int(width * self.max_img_size / height)
                height = self.max_img_size
            else:
                height = int(height * self.max_img_size / width)
                width = self.max_img_size
            image_tensor = T.resize(
                image_tensor,
                (height, width),
                interpolation=T.InterpolationMode.BICUBIC,
            )
        channels, height, width = image_tensor.shape
        height = (height // 14) * 14
        width = (width // 14) * 14
        image_tensor = tvf.CenterCrop((height, width))(image_tensor)[None, ...]
        descriptors = self.extractor(image_tensor)
        global_descriptor = self.vlad.generate(descriptors.cpu().squeeze())
        return global_descriptor.detach().cpu().numpy().astype(np.float32)


class DinoGemRuntime:
    def __init__(self, config: MethodConfig, device: torch.device) -> None:
        demo_path = str(DEMO_DIR)
        if demo_path in sys.path:
            sys.path.remove(demo_path)
        from dino_extractor import ViTExtractor

        sys.path.insert(0, demo_path)

        self.device = device
        self.model_type = str(config.params["model"])
        self.layer = int(config.params["layer"])
        self.facet = str(config.params["facet"])
        self.gem_p = float(config.params["gem_p"])
        self.extractor = ViTExtractor(
            self.model_type,
            stride=4,
            device=str(device),
        )

    @torch.inference_mode()
    def extract(self, image: np.ndarray) -> np.ndarray:
        batch, _ = self.extractor.preprocess(image, load_size=(224, 224))
        descriptors = self.extractor.extract_descriptors(
            batch.to(self.device),
            layer=self.layer,
            facet=self.facet,
        )
        patch_descriptors = descriptors.squeeze()
        pooled = torch.mean(
            torch.abs(patch_descriptors) ** self.gem_p,
            dim=-2,
        ) ** (1.0 / self.gem_p)
        pooled = F.normalize(pooled, dim=-1)
        return pooled.detach().cpu().numpy().astype(np.float32)


class ClipRuntime:
    def __init__(self, config: MethodConfig, device: torch.device) -> None:
        import open_clip

        model_name = str(config.params["model"])
        pretrained = str(config.params["pretrained"])
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name,
            pretrained=pretrained,
        )
        self.model = self.model.eval().to(device)
        self.device = device

    @torch.inference_mode()
    def extract(self, image: np.ndarray) -> np.ndarray:
        tensor = self.preprocess(Image.fromarray(image).convert("RGB"))
        tensor = tensor.unsqueeze(0).to(self.device)
        descriptor = self.model.encode_image(tensor)
        descriptor = F.normalize(descriptor, dim=-1)
        return descriptor.detach().cpu().numpy().ravel().astype(np.float32)


def build_method_configs(methods: Sequence[str], sweep: bool) -> List[MethodConfig]:
    configs: List[MethodConfig] = []
    if "dino_vlad" in methods:
        domains = ["aerial", "urban", "indoor"] if sweep else ["aerial"]
        for domain in domains:
            configs.append(
                MethodConfig(
                    method="dino_vlad",
                    label=f"AnyLoc-VLAD-DINOv2 ({domain})",
                    params={
                        "model": "dinov2_vitg14",
                        "layer": 31,
                        "facet": "value",
                        "clusters": 32,
                        "domain": domain,
                    },
                )
            )
    if "dino_gem" in methods:
        models = ["dino_vits8", "dino_vitb8"] if sweep else ["dino_vits8"]
        for model in models:
            configs.append(
                MethodConfig(
                    method="dino_gem",
                    label=f"DINO-GEM ({model})",
                    params={
                        "model": model,
                        "layer": 11,
                        "facet": "key",
                        "gem_p": 3.0,
                    },
                )
            )
    if "clip" in methods:
        presets = (
            [("ViT-B-32", "laion2b_s34b_b79k"), ("ViT-B-16", "openai")]
            if sweep
            else [("ViT-B-32", "laion2b_s34b_b79k")]
        )
        for model, pretrained in presets:
            configs.append(
                MethodConfig(
                    method="clip",
                    label=f"CLIP ({model})",
                    params={"model": model, "pretrained": pretrained},
                )
            )
    return configs


def runtime_for_config(
    config: MethodConfig,
    device: torch.device,
    cache_root: Path,
    download_cache: bool,
    max_img_size: int,
) -> object:
    if config.method == "dino_vlad":
        return DinoVladRuntime(
            config,
            device,
            cache_root,
            download_cache,
            max_img_size,
        )
    if config.method == "dino_gem":
        return DinoGemRuntime(config, device)
    if config.method == "clip":
        return ClipRuntime(config, device)
    raise ValueError(f"Unknown method: {config.method}")


def retrieve(
    runtime: object,
    query: QueryFrame,
    search_candidates: Sequence[SearchCandidate],
    src: rasterio.io.DatasetReader,
    tile_size: int,
    top_k: int,
) -> List[RetrievalResult]:
    query_descriptor = runtime.extract(query.image)
    results: List[RetrievalResult] = []
    for search_candidate in search_candidates:
        tile = read_candidate(src, search_candidate.candidate, tile_size)
        descriptor = runtime.extract(tile)
        similarity = float(np.dot(query_descriptor, descriptor))
        results.append(
            RetrievalResult(
                candidate=search_candidate.candidate,
                similarity=similarity,
                distance_m=search_candidate.distance_m,
                bearing_deg=search_candidate.bearing_deg,
                heading_offset_deg=search_candidate.heading_offset_deg,
                heading_label=search_candidate.heading_label,
                inside=search_candidate.inside,
            )
        )
    results.sort(key=lambda result: result.similarity, reverse=True)
    return results[:top_k]


def plot_map(
    ax: plt.Axes,
    src: rasterio.io.DatasetReader,
    query: QueryFrame,
    radius_m: float,
    results: Sequence[RetrievalResult],
) -> None:
    height = 700
    width = max(1, int(height * src.width / src.height))
    array = src.read([1, 2, 3], out_shape=(3, height, width))
    array = np.moveaxis(array, 0, -1)
    west, south, east, north = rasterio.warp.transform_bounds(
        src.crs,
        "EPSG:4326",
        *src.bounds,
    )
    ax.imshow(array, extent=(west, east, south, north), origin="upper")

    geod = Geod(ellps="WGS84")
    region_lons: List[float] = []
    region_lats: List[float] = []
    for azimuth in range(0, 360, 45):
        lon, lat, _ = geod.fwd(query.lon, query.lat, azimuth, radius_m)
        region_lons.append(lon)
        region_lats.append(lat)
    margin = 0.001
    ax.set_xlim(min(region_lons) - margin, max(region_lons) + margin)
    ax.set_ylim(min(region_lats) - margin, max(region_lats) + margin)

    ax.scatter(query.lon, query.lat, marker="*", s=180, c="yellow", edgecolor="black")
    ax.annotate("GPS", (query.lon, query.lat), xytext=(5, 5), textcoords="offset points")
    for offset in (-10.0, 0.0, 10.0):
        lon, lat, _ = geod.fwd(
            query.lon,
            query.lat,
            query.heading + offset,
            radius_m,
        )
        ax.plot([query.lon, lon], [query.lat, lat], "--", linewidth=1.2)
    for rank, result in enumerate(results, 1):
        color = "lime" if result.inside else "red"
        ax.scatter(
            result.candidate.lon,
            result.candidate.lat,
            marker="o",
            s=65,
            c=color,
            edgecolor="black",
        )
        ax.annotate(
            str(rank),
            (result.candidate.lon, result.candidate.lat),
            xytext=(4, 4),
            textcoords="offset points",
        )
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.25)


def make_query_map_page(
    query: QueryFrame,
    src: rasterio.io.DatasetReader,
    radius_results: Dict[float, Sequence[RetrievalResult]],
    radii_km: Sequence[float],
) -> plt.Figure:
    fig, axes = plt.subplots(1, len(radii_km), figsize=(14, 7))
    if len(radii_km) == 1:
        axes = [axes]
    for ax, radius_km in zip(axes, radii_km):
        plot_map(ax, src, query, radius_km * 1000.0, radius_results[radius_km])
        ax.set_title(f"{radius_km:g} km search region")
    fig.suptitle(
        f"Frame {query.frame_id:06d} | GPS {query.lat:.6f}, {query.lon:.6f} "
        f"| heading {query.heading:.1f} deg"
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig


def make_result_grid(
    query: QueryFrame,
    config: MethodConfig,
    radius_km: float,
    results: Sequence[RetrievalResult],
    src: rasterio.io.DatasetReader,
    tile_size: int,
) -> plt.Figure:
    fig, axes = plt.subplots(1, max(1, len(results)), figsize=(16, 5))
    if len(results) == 1:
        axes = [axes]
    for rank, (ax, result) in enumerate(zip(axes, results), 1):
        tile = read_candidate(src, result.candidate, tile_size)
        ax.imshow(tile)
        border = "lime" if result.inside else "red"
        for spine in ax.spines.values():
            spine.set_edgecolor(border)
            spine.set_linewidth(5)
        ax.set_title(
            f"#{rank} sim {result.similarity:.4f}\n"
            f"dist {result.distance_m:.1f} m | {result.heading_label}",
            fontsize=10,
        )
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(
        f"Frame {query.frame_id:06d} | {config.label} | "
        f"{radius_km:g} km | green=in region, red=outside"
    )
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    return fig


def make_summary_page(
    best_summary: pd.DataFrame,
    detailed_summary: pd.DataFrame,
    page_number: int,
) -> plt.Figure:
    fig, axes = plt.subplots(2, 1, figsize=(11.7, 8.3), gridspec_kw={"height_ratios": [1, 3]})
    axes[0].axis("off")
    axes[1].axis("off")
    axes[0].text(
        0,
        1,
        "AnyLoc/DINO/CLIP flight retrieval report",
        fontsize=18,
        fontweight="bold",
        va="top",
    )
    axes[0].text(
        0,
        0.82,
        "Best configuration is ranked by mean top-5 cosine similarity. "
        "Similarity is not ground-truth validation.",
        fontsize=10,
        va="top",
    )
    best_columns = [
        "query_id",
        "radius_km",
        "label",
        "top1_similarity",
        "top1_distance_m",
        "mean_top5_similarity",
    ]
    axes[0].table(
        cellText=best_summary[best_columns].round(4).values,
        colLabels=best_columns,
        loc="lower left",
        colWidths=[0.12, 0.10, 0.28, 0.15, 0.17, 0.18],
    )
    detail_columns = [
        "query_id",
        "radius_km",
        "label",
        "top1_similarity",
        "top1_distance_m",
        "mean_top5_similarity",
        "mean_top5_distance_m",
        "inside_count",
    ]
    axes[1].table(
        cellText=detailed_summary[detail_columns].round(4).values,
        colLabels=detail_columns,
        loc="upper left",
        colWidths=[0.10, 0.08, 0.24, 0.13, 0.13, 0.14, 0.14, 0.10],
    )
    axes[1].set_title(f"Detailed summary (page {page_number})")
    fig.tight_layout()
    return fig


def write_report(
    output: Path,
    queries: Sequence[QueryFrame],
    src: rasterio.io.DatasetReader,
    radii_km: Sequence[float],
    configs: Sequence[MethodConfig],
    all_results: Dict[Tuple[int, str, float], Sequence[RetrievalResult]],
    summary_df: pd.DataFrame,
    tile_size: int,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(output) as pdf:
        detailed = summary_df.sort_values(
            ["query_id", "radius_km", "mean_top5_similarity"],
            ascending=[True, True, False],
        )
        best = detailed.drop_duplicates(["query_id", "radius_km"])
        page_size = 20
        for page_index, start in enumerate(range(0, len(detailed), page_size), 1):
            chunk = detailed.iloc[start : start + page_size]
            fig = make_summary_page(best, chunk, page_index)
            pdf.savefig(fig)
            plt.close(fig)

        for query in queries:
            radius_results = {
                radius_km: all_results[(query.frame_id, configs[0].config_id, radius_km)]
                for radius_km in radii_km
            }
            fig = make_query_map_page(query, src, radius_results, radii_km)
            pdf.savefig(fig)
            plt.close(fig)

            for config in configs:
                for radius_km in radii_km:
                    results = all_results[(query.frame_id, config.config_id, radius_km)]
                    fig = make_result_grid(
                        query,
                        config,
                        radius_km,
                        results,
                        src,
                        tile_size,
                    )
                    pdf.savefig(fig)
                    plt.close(fig)


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return torch.device(requested)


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
    parser.add_argument("--output", type=Path, default=Path("anyLoctest.pdf"))
    parser.add_argument("--cache-dir", type=Path, default=ANYLOC_ROOT / "cache")
    parser.add_argument("--first-n", type=int, default=5)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--radii-km", nargs="+", default=["1,2"])
    parser.add_argument("--heading-tolerance-deg", type=float, default=10.0)
    parser.add_argument(
        "--heading-offsets",
        nargs="+",
        default=["-10,0,10"],
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["dino_vlad", "dino_gem", "clip"],
    )
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--tile-size", type=int, default=512)
    parser.add_argument("--tile-overlap", type=float, default=0.25)
    parser.add_argument("--max-img-size", type=int, default=1024)
    parser.add_argument(
        "--download-cache",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.radii_km = parse_csv_values(args.radii_km)
    args.heading_offsets = parse_csv_values(args.heading_offsets)
    args.methods = parse_method_values(args.methods)
    if args.first_n <= 0 or args.top_k <= 0:
        raise ValueError("first-n and top-k must be positive")
    if args.tile_size <= 0 or args.max_img_size <= 0:
        raise ValueError("tile-size and max-img-size must be positive")

    queries = load_queries(
        args.frames_dir,
        args.metadata,
        args.gps_csv,
        args.first_n,
    )
    with rasterio.open(args.ortho) as src:
        candidates = build_candidates(src, args.tile_size, args.tile_overlap)
        if args.dry_run:
            for query in queries:
                print(
                    f"Frame {query.frame_id:06d}: "
                    f"GPS ({query.lat:.6f}, {query.lon:.6f}), "
                    f"heading {query.heading:.1f} deg"
                )
                for radius_km in args.radii_km:
                    selected = filter_candidates(
                        query,
                        candidates,
                        radius_km * 1000.0,
                        args.heading_tolerance_deg,
                        args.heading_offsets,
                    )
                    print(
                        f"  {radius_km:g} km: {len(selected)} heading-constrained tiles"
                    )
            return

        configs = build_method_configs(args.methods, args.sweep)
        device = resolve_device(args.device)
        runtimes = [
            runtime_for_config(
                config,
                device,
                args.cache_dir,
                args.download_cache,
                args.max_img_size,
            )
            for config in configs
        ]

        all_results: Dict[Tuple[int, str, float], Sequence[RetrievalResult]] = {}
        result_rows: List[Dict[str, object]] = []
        summary_rows: List[Dict[str, object]] = []
        for query in queries:
            for radius_km in args.radii_km:
                search_candidates = filter_candidates(
                    query,
                    candidates,
                    radius_km * 1000.0,
                    args.heading_tolerance_deg,
                    args.heading_offsets,
                )
                if not search_candidates:
                    raise ValueError(
                        f"No orthophoto tiles in {radius_km:g} km heading region "
                        f"for frame {query.frame_id}"
                    )
                for config, runtime in zip(configs, runtimes):
                    results = retrieve(
                        runtime,
                        query,
                        search_candidates,
                        src,
                        args.tile_size,
                        args.top_k,
                    )
                    key = (query.frame_id, config.config_id, radius_km)
                    all_results[key] = results
                    for rank, result in enumerate(results, 1):
                        result_rows.append(
                            {
                                "query_id": query.frame_id,
                                "radius_km": radius_km,
                                "method": config.method,
                                "label": config.label,
                                "config_id": config.config_id,
                                "rank": rank,
                                "similarity": result.similarity,
                                "distance_m": result.distance_m,
                                "bearing_deg": result.bearing_deg,
                                "heading_offset_deg": result.heading_offset_deg,
                                "inside": result.inside,
                                "candidate_id": result.candidate.id,
                                "candidate_lon": result.candidate.lon,
                                "candidate_lat": result.candidate.lat,
                            }
                        )
                    summary_rows.append(
                        {
                            "query_id": query.frame_id,
                            "radius_km": radius_km,
                            "method": config.method,
                            "label": config.label,
                            "config_id": config.config_id,
                            "top1_similarity": results[0].similarity,
                            "top1_distance_m": results[0].distance_m,
                            "mean_top5_similarity": float(
                                np.mean([result.similarity for result in results])
                            ),
                            "mean_top5_distance_m": float(
                                np.mean([result.distance_m for result in results])
                            ),
                            "inside_count": sum(result.inside for result in results),
                            "top5_count": len(results),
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
            configs,
            all_results,
            summary_df,
            args.tile_size,
        )
        print(f"Saved {output}")
        print(f"Saved {result_csv}")
        print(f"Saved {summary_csv}")

'''
micromamba run -n anyLocEnv python C:\github\AnyLoc\search_test.py --first-n 5 --radii-km 1,2 --methods dino_gem,clip --sweep --output C:\github\AnyLoc\anyLoctest.pdf

micromamba run -n anyLocEnv python C:\github\AnyLoc\search_test.py --first-n 5 --radii-km 1,2 --methods dino_gem,clip --sweep --output C:\github\AnyLoc\anyLoctest.pdf

C:\github\AnyLoc\cache\vocabulary\dinov2_vitg14\l31_value_c32\aerial\c_centers.pt

micromamba run -n anyLocEnv python C:\github\AnyLoc\search_test2.py --first-n 5 --radii-km 1,2 --top-k 5 --output "E:\OneDrive - Israel Aerospace Industries\flight_experiment_2026-11-27_11-13-08_214\datasets\session_050371_062970\AnyLoc\anyLoctest2.pdf"

'''
if __name__ == "__main__":
    main()
