"""公交路网训练沙盘：单进程/双进程两种跑法，确定性参数训练与版本化邻接。"""

from .network import Network, build_network
from .dataset import Dataset, Trip, generate_trips, load_csv, build_dataset
from .versioning import AdjacencySnapshot, VersionManager, Handover
from .model import init_parameters, edge_batch_mean, update_edge, dijkstra, ENGINE_SEED
from .engine import TrainingEngine

__all__ = [
    "Network",
    "build_network",
    "Dataset",
    "Trip",
    "generate_trips",
    "load_csv",
    "build_dataset",
    "AdjacencySnapshot",
    "VersionManager",
    "Handover",
    "init_parameters",
    "edge_batch_mean",
    "update_edge",
    "dijkstra",
    "TrainingEngine",
    "ENGINE_SEED",
]
