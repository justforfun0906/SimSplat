"""Native standard-3DGS GPU renderer and Isaac Lab Visual Observation Provider for SimSplat.

Loads standard 3D Gaussian Splatting `.ply` files with zero external `plyfile`
dependency (pure NumPy binary parser), renders batched egocentric Unitree G1
torso-camera RGB views via `gsplat.rasterization`, and encodes them with the
frozen DINOv3 visual backbone from `omega_nav`.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import importlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

from simsplat.paths import ISAAC_NAV_DIR, OMEGA_DIR

_PLY_SCALAR_MAP = {
    "float": "<f4",
    "float32": "<f4",
    "double": "<f8",
    "float64": "<f8",
    "uchar": "|u1",
    "uint8": "|u1",
    "char": "|i1",
    "int8": "|i1",
    "ushort": "<u2",
    "uint16": "<u2",
    "short": "<i2",
    "int16": "<i2",
    "uint": "<u4",
    "uint32": "<u4",
    "int": "<i4",
    "int32": "<i4",
}


def load_3dgs_ply_numpy(path: Path, device: str = "cuda") -> dict[str, torch.Tensor]:
    """Parse a binary little-endian standard 3DGS PLY file into GPU tensors without plyfile."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing 3DGS PLY asset: {path}")

    with open(path, "rb") as f:
        header_lines: list[str] = []
        while True:
            raw_line = f.readline()
            if not raw_line:
                raise ValueError(f"Unexpected EOF before end_header in {path}")
            line = raw_line.decode("ascii").strip()
            header_lines.append(line)
            if line == "end_header":
                break

        if not any(l == "format binary_little_endian 1.0" for l in header_lines):
            raise ValueError(f"Only binary_little_endian 1.0 PLY is supported: {path}")

        n_vertices = None
        in_vertex = False
        fields: list[tuple[str, str]] = []
        for line in header_lines:
            if line.startswith("element "):
                parts = line.split()
                if parts[1] == "vertex":
                    n_vertices = int(parts[2])
                    in_vertex = True
                else:
                    in_vertex = False
            elif line.startswith("property ") and in_vertex:
                parts = line.split()
                if len(parts) != 3 or parts[1] not in _PLY_SCALAR_MAP:
                    raise ValueError(f"Unsupported PLY vertex property line: {line}")
                fields.append((parts[2], _PLY_SCALAR_MAP[parts[1]]))

        if n_vertices is None or n_vertices <= 0:
            raise ValueError(f"Invalid vertex count {n_vertices} in {path}")

        dtype = np.dtype(fields)
        data = np.fromfile(f, dtype=dtype, count=n_vertices)
        if len(data) != n_vertices:
            raise ValueError(f"Short read in {path}: expected {n_vertices}, got {len(data)}")

    names = set(data.dtype.names or ())
    means = np.stack([data["x"], data["y"], data["z"]], axis=1).astype(np.float32)
    opac = np.asarray(data["opacity"], dtype=np.float32)
    scales = np.stack([data["scale_0"], data["scale_1"], data["scale_2"]], axis=1).astype(np.float32)
    quats = np.stack([data["rot_0"], data["rot_1"], data["rot_2"], data["rot_3"]], axis=1).astype(np.float32)
    f_dc = (
        np.stack([data[f"f_dc_{i}"] for i in range(3)], axis=1)
        .astype(np.float32)
        .reshape(-1, 3, 1)
        .transpose(0, 2, 1)
    )
    rest_names = sorted([n for n in names if n.startswith("f_rest_")], key=lambda s: int(s.split("_")[-1]))
    if rest_names:
        k_rest = len(rest_names) // 3
        f_rest = np.column_stack([data[n] for n in rest_names]).astype(np.float32)
        shN = f_rest.reshape(-1, 3, k_rest).transpose(0, 2, 1)
    else:
        shN = np.zeros((n_vertices, 0, 3), dtype=np.float32)

    return {
        "means": torch.as_tensor(means, device=device).contiguous(),
        "opacities": torch.as_tensor(opac, device=device).contiguous(),
        "scales": torch.as_tensor(scales, device=device).contiguous(),
        "quats": torch.as_tensor(quats, device=device).contiguous(),
        "sh0": torch.as_tensor(f_dc, device=device).contiguous(),
        "shN": torch.as_tensor(shN, device=device).contiguous(),
    }


def _load_gsplat_rasterization():
    """Import stock 3DGS rasterization from site-packages or workspace OMeGa checkout."""
    try:
        mod = importlib.import_module("gsplat.rendering")
        return mod.rasterization
    except ImportError:
        if OMEGA_DIR.exists() and str(OMEGA_DIR) not in sys.path:
            sys.path.insert(0, str(OMEGA_DIR))
        mod = importlib.import_module("gsplat.rendering")
        return mod.rasterization


@dataclass
class SimSplatRendererCfg:
    splat_ply: str
    width: int = 224
    height: int = 224
    horizontal_fov_degrees: float = 90.0
    camera_chunk: int = 16
    near_plane: float = 0.05
    far_plane: float = 30.0
    packed: bool = False
    sh_degree: int = 3


class SimSplat3DGSRenderer:
    """High-speed frozen 3DGS RGB renderer shared across all vectorized Isaac Lab environments."""

    def __init__(self, cfg: SimSplatRendererCfg, device: str = "cuda"):
        self.cfg = cfg
        self.device = torch.device(device)
        if min(cfg.width, cfg.height, cfg.camera_chunk) <= 0:
            raise ValueError("Image dimensions and camera_chunk must be positive")

        self.rasterize = _load_gsplat_rasterization()
        raw = load_3dgs_ply_numpy(Path(cfg.splat_ply), device=str(self.device))
        self.means = raw["means"]
        self.quats = raw["quats"]
        self.scales = torch.exp(raw["scales"])
        self.opacities = torch.sigmoid(raw["opacities"])
        self.colors = torch.cat([raw["sh0"], raw["shN"]], dim=1).contiguous()
        k_sh = self.colors.shape[1]
        inferred_deg = max(0, int(round(math.sqrt(k_sh))) - 1)
        self.sh_degree = min(cfg.sh_degree, inferred_deg)
        self.num_splats = int(self.means.shape[0])

        focal = cfg.width / (2.0 * math.tan(math.radians(cfg.horizontal_fov_degrees) / 2.0))
        self.K = torch.tensor(
            [[focal, 0.0, cfg.width / 2.0], [0.0, focal, cfg.height / 2.0], [0.0, 0.0, 1.0]],
            device=self.device,
            dtype=torch.float32,
        )
        self.metrics: dict[str, float] = {}

    @torch.inference_mode()
    def render(self, camera_to_splat: torch.Tensor) -> torch.Tensor:
        """Render batched [N, 4, 4] OpenCV camera-to-splat poses into float32 [N, H, W, 3] RGB."""
        camera_to_splat = camera_to_splat.to(device=self.device, dtype=torch.float32)
        if camera_to_splat.ndim != 3 or camera_to_splat.shape[1:] != (4, 4):
            raise ValueError(f"Expected [N, 4, 4] camera transforms, got {tuple(camera_to_splat.shape)}")
        if not torch.isfinite(camera_to_splat).all():
            raise ValueError("Non-finite camera transform passed to SimSplat3DGSRenderer")

        torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        images: list[torch.Tensor] = []
        for offset in range(0, len(camera_to_splat), self.cfg.camera_chunk):
            cams = camera_to_splat[offset : offset + self.cfg.camera_chunk]
            viewmats = torch.linalg.inv(cams)
            Ks = self.K[None].expand(len(cams), -1, -1).contiguous()
            renders, _, _ = self.rasterize(
                means=self.means,
                quats=self.quats,
                scales=self.scales,
                opacities=self.opacities,
                colors=self.colors,
                viewmats=viewmats,
                Ks=Ks,
                width=self.cfg.width,
                height=self.cfg.height,
                sh_degree=self.sh_degree,
                near_plane=self.cfg.near_plane,
                far_plane=self.cfg.far_plane,
                packed=self.cfg.packed,
                render_mode="RGB",
            )
            images.append(renders[..., :3].clamp(0.0, 1.0))

        result = torch.cat(images, dim=0)
        torch.cuda.synchronize(self.device)
        elapsed = max(time.perf_counter() - t0, 1e-9)
        self.metrics = {
            "renderer/fps": float(len(result) / elapsed),
            "renderer/latency_ms": float(elapsed * 1000.0),
            "renderer/batch_size": int(len(result)),
            "system/gpu_memory": float(torch.cuda.memory_allocated(self.device)),
        }
        if not torch.isfinite(result).all():
            raise FloatingPointError("Non-finite RGB rendered by SimSplat3DGSRenderer")
        return result

    def config(self) -> dict:
        return asdict(self.cfg)


def build_splat_to_isaac_transform(scene_config: Path | None = None, floor_z: float = 0.0) -> np.ndarray:
    """Build 4x4 transform mapping SimSplat scanner/world coordinates into Isaac navigation frame.

    When collision meshes are floor-shifted by `-floor_z` during navigation preparation
    (e.g., via `floor_level_z_in_source` in `gt_scene.json`), `splat_to_isaac` equals
    `omega_to_isaac @ Translation(0, 0, -floor_z)`.
    """
    if scene_config is not None and Path(scene_config).exists():
        omega_to_isaac = np.asarray(json.loads(Path(scene_config).read_text())["omega_to_isaac"], dtype=np.float64)
    else:
        omega_to_isaac = np.eye(4, dtype=np.float64)
    shift = np.eye(4, dtype=np.float64)
    shift[2, 3] = -float(floor_z)
    return omega_to_isaac @ shift


class SimSplatVisualObservation:
    """Drop-in `omega_nav` ObservationProvider rendering live 3DGS RGB -> frozen DINOv3."""

    def __init__(
        self,
        renderer_cfg: SimSplatRendererCfg,
        encoder_cfg=None,
        device: str = "cuda",
        camera_link: str = "torso_link",
        camera_translation: tuple[float, float, float] = (0.12, 0.0, 0.22),
        scene_config: Path | None = None,
        floor_z: float = 0.0,
    ):
        if str(ISAAC_NAV_DIR) not in sys.path:
            sys.path.insert(0, str(ISAAC_NAV_DIR))
        from omega_nav.visual_encoder import FrozenVisualEncoder

        self.renderer = SimSplat3DGSRenderer(renderer_cfg, device=device)
        self.encoder = FrozenVisualEncoder(encoder_cfg, device=device)
        self.feature_dim = int(self.encoder.feature_dim)
        self.camera_link = camera_link
        self.camera_translation = tuple(float(v) for v in camera_translation)
        self.floor_z = float(floor_z)
        self.transform = torch.tensor(
            build_splat_to_isaac_transform(scene_config, floor_z=self.floor_z),
            device=device,
            dtype=torch.float64,
        )
        self.cached_key = None
        self.cache_epoch = 0
        self.metrics: dict[str, float] = {}
        self.rgb: torch.Tensor | None = None
        self.cached_features: torch.Tensor | None = None
        self.render_calls = 0

    def reset(self, env_ids: torch.Tensor):
        self.cache_epoch += 1
        self.cached_key = None

    def features(self, env) -> torch.Tensor:
        from omega_nav.camera_geometry import ego_camera_pose

        key = (env.sim._physics_step_count, self.cache_epoch)
        if self.cached_key != key:
            index = env.robot.body_names.index(self.camera_link)
            pose = env.robot.data.body_pose_w.torch[:, index].double()
            camera_to_splat = ego_camera_pose(pose, env.scene.env_origins.double(), self.transform, self.camera_translation)
            self.rgb = self.renderer.render(camera_to_splat)
            t0 = time.perf_counter()
            feature = self.encoder(self.rgb)
            torch.cuda.synchronize(env.device)
            with torch.inference_mode(False):
                self.cached_features = feature.detach().clone()
            self.metrics = {
                **self.renderer.metrics,
                "encoder/latency_ms": float((time.perf_counter() - t0) * 1000.0),
                "system/gpu_memory": float(torch.cuda.memory_allocated(env.device)),
            }
            self.cached_key = key
            self.render_calls += 1
        env.extras.setdefault("log", {}).update(self.metrics)
        return self.cached_features

    def save_ego_grid(self, out_path: Path, max_imgs: int = 8) -> Path | None:
        """Save latest live egocentric RGB observations [N, H, W, 3] as a PNG strip."""
        if self.rgb is None or len(self.rgb) == 0:
            return None
        import cv2

        imgs = (self.rgb[:max_imgs].detach().clamp(0.0, 1.0).cpu().numpy() * 255.0).astype(np.uint8)
        n = len(imgs)
        cols = min(4, n)
        rows = math.ceil(n / cols)
        h, w = imgs[0].shape[:2]
        canvas = np.zeros((rows * h, cols * w, 3), dtype=np.uint8)
        for idx, im in enumerate(imgs):
            r, c = divmod(idx, cols)
            canvas[r * h : (r + 1) * h, c * w : (c + 1) * w] = im
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
        return out_path

    def config(self) -> dict:
        return {
            "kind": "simsplat_visual_3dgs",
            "renderer": self.renderer.config(),
            "encoder": self.encoder.config(),
            "camera_link": self.camera_link,
            "camera_translation": list(self.camera_translation),
            "floor_z": self.floor_z,
            "omega_to_isaac": self.transform.cpu().tolist(),
        }
