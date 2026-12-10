"""公交路网训练沙盘：单进程/双进程两种跑法，确定性参数训练与版本化邻接。"""

from .network import Network, build_network
from .dataset import Dataset, Trip, generate_trips, load_csv, build_dataset
from .versioning import AdjacencySnapshot, VersionManager, Handover
from .model import init_parameters, edge_batch_mean, update_edge, dijkstra, ENGINE_SEED
from .engine import TrainingEngine
from .quantiles import GraphQuantileModel, StationQuantile, DEFAULT_QUANTILE
from .partitioned import (
    PartitionPlan,
    ZoneShard,
    TripRequest,
    TripPrediction,
    WholeGraphPredictor,
    MixedBatchPredictor,
    parity_report,
    WALK_MARGIN_SECONDS,
    PRED_PARITY_TOL_S,
)
from .tapes import (
    SealedTape,
    TapeLibrary,
    build_tape_library,
    TAPE_SEED,
    N_TAPES,
    N_HARD_MISSES,
    HARD_MISS_INDICES,
)
from .tickets import (
    Ticket,
    TicketLedger,
    TicketError,
    TicketConflictError,
    TicketStateError,
    TicketVoidedError,
)
from .release import ReleaseService, ReleaseDecision, Connection, ReleaseBlockedError
from .connect_flow import (
    ConnectWorld,
    build_world,
    run_parity_gate,
    run_tape_gate,
    run_inprocess_stress,
)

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
    "GraphQuantileModel",
    "StationQuantile",
    "DEFAULT_QUANTILE",
    "PartitionPlan",
    "ZoneShard",
    "TripRequest",
    "TripPrediction",
    "WholeGraphPredictor",
    "MixedBatchPredictor",
    "parity_report",
    "WALK_MARGIN_SECONDS",
    "PRED_PARITY_TOL_S",
    "SealedTape",
    "TapeLibrary",
    "build_tape_library",
    "TAPE_SEED",
    "N_TAPES",
    "N_HARD_MISSES",
    "HARD_MISS_INDICES",
    "Ticket",
    "TicketLedger",
    "TicketError",
    "TicketConflictError",
    "TicketStateError",
    "TicketVoidedError",
    "ReleaseService",
    "ReleaseDecision",
    "Connection",
    "ReleaseBlockedError",
    "ConnectWorld",
    "build_world",
    "run_parity_gate",
    "run_tape_gate",
    "run_inprocess_stress",
]
