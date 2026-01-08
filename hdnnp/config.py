"""
hdnnp.config

Configuration parameters for the HDNNP model and symmetry-function calculations.
(Modified for reduced surrogate candidates)
"""

from pathlib import Path
from typing import List, Tuple, Any, Dict, Union, Optional

# ------------------------------------------------------------------
# Project Structure Configuration
# ------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
CHECKPOINT_DIR: Path = PROJECT_ROOT / "chkpt"
SPLITS_FILENAME: str = "splits.json"
TRAINED_MODEL_FILENAME: str = "model_fullbatch.pt"
SF_RANGE_FILENAME: str = "sf_range.pt"

# ------------------------------------------------------------------
# Execution Environment
# ------------------------------------------------------------------
DEVICE: str = "auto"
CPU_USAGE_RATIO: float = 0.40
NUMERICAL_EPSILON: float = 1e-8

# ------------------------------------------------------------------
# Data Extraction Configuration (for run_extract.py)
# ------------------------------------------------------------------
NPZ_FILENAME_FORMAT: str = "{prefix}_frame{frame_num:04d}.npz"

# ------------------------------------------------------------------
# Data Splitting Configuration (for make_splits.py)
# ------------------------------------------------------------------
SPLIT_SEED: int = 1234
SPLIT_TRAIN_FRACTION: float = 0.8
SPLIT_VALID_FRACTION: float = 0.1

# ------------------------------------------------------------------
# DataLoader Configuration
# ------------------------------------------------------------------
DATALOADER_TRAIN_BATCH_SIZE: int = 64
DATALOADER_INFER_BATCH_SIZE: int = 128
DATALOADER_SHUFFLE_TRAIN: bool = False
DATALOADER_SHUFFLE_INFER: bool = False
DATALOADER_NUM_WORKERS: int = 0
DATALOADER_PIN_MEMORY: bool = True

# ------------------------------------------------------------------
# Symmetry Function Configuration
# ------------------------------------------------------------------
R_CUT: float = 4.0
G2_RS: List[float] = [0.0]
G2_ETA: List[float] = [0.01, 0.05, 0.1]
G3_ETA: List[float] = [0.01, 0.1]
G3_LAM: List[int] = [1, -1]
G3_ZET: List[float] = [1.0, 4.0]
SPECIES: Tuple[str, ...] = ("Al", "Fe", "Pt")
Z2ELEMENT: Dict[int, str] = {13: "Al", 26: "Fe", 78: "Pt"}

# ------------------------------------------------------------------
# Model Configuration
# ------------------------------------------------------------------
HIDDEN_LAYERS: List[int] = [60, 60]
USE_DROPOUT: bool = False
DROPOUT_RATE: float = 0.001

# ------------------------------------------------------------------
# Surrogate Design Configuration (★ 修正箇所: 候補数削減設定 ★)
# ------------------------------------------------------------------
# --- グリッド探索の刻み数を削減 ---
# 以前: Lattice=10, CA=4, Strain=5 -> 組み合わせ爆発の原因
# 修正: これらを減らすことで、全ジェネレータの生成数を一律で削減します。
SURROGATE_DESIGN_LATTICE_STEPS: int = 4       # 10 -> 4 (各構造につき試行する格子定数の数)
SURROGATE_DESIGN_CA_RATIO_STEPS: int = 2      # 4 -> 2 (六方晶などのc/a比のバリエーション)
SURROGATE_DESIGN_MAX_STRAIN: float = 0.05     # 0.10 -> 0.05 (極端な歪みはDFT収束しにくいため範囲を狭める)
SURROGATE_DESIGN_STRAIN_STEPS: int = 2        # 5 -> 2 (歪みパターンの刻み数)

# --- ジェネレータの選別 ---
# 研究テーマ (Al-Fe-Pt ドープ系) に関連性が高いものだけを True にします。
SURROGATE_GENERATORS_ENABLED: Dict[str, bool] = {
    "elemental": True,         # [基本] 単体 (必須)
    "simple_prototype": True,  # [基本] 二元系プロトタイプ
    "intermetallic": True,     # [重要] 金属間化合物 (L12, Heuslerなど Al-Fe-Pt で重要)
    "specific_ternary": True,  # [最重要] Al-Fe-Pt 専用の構造
    "tcp": True,               # [重要] 複雑合金相 (Frank-Kasper相など)
    "laves": True,             # [重要] ラーベス相
    "doped_alloy": True,       # [最重要] ドープ構造 (本研究の核心)
    
    # --- 以下は削減対象 (False) ---
    "orthorhombic": False,     # [削減] Al13Fe4系には優先度低
    "ternary_fcc": False,      # [削減] intermetallic/doped_alloy と重複しやすい
    "ternary_b2": False,       # [削減] 同上
    "ternary_hexagonal": False,# [削減] 同上
    "perovskite": False,       # [削減] 酸化物向けが多く、この系では優先度低
    
    # --- 変形・欠陥系 ---
    "strained": True,          # [重要] 学習データのVirial応力分布を広げるために必要
    "rattled": True,           # [重要] 平衡点付近のサンプリングに不可欠
    "surface": False,          # [削減] 計算コストが非常に高いため、バルク中心なら不要
    "defect": True,            # [重要] ドープと同様に点欠陥は重要
    "random_alloy": False,     # [削減] スーパーセル計算コストが高いため一旦除外
}

# ------------------------------------------------------------------
# Training Configuration
# ------------------------------------------------------------------
USE_FORCE_TRAINING: bool = True
EXTRAPOLATION_CHECK_ENABLED: bool = True
SET_RANDOM_SEED: bool = False
RANDOM_SEED_VALUE: int = 42
OPTIMIZER_NAME: str = "LBFGS"
OPTIMIZER_PARAMS: Dict[str, Any] = {
    "LBFGS": {
        "lr": 0.1,
        "max_iter": 200,
        "line_search_fn": "strong_wolfe",
        "history_size": 100,
        "tolerance_grad": 1e-7,
        "tolerance_change": 1e-9,
    },
    "Adam": {
        "lr": 1e-3,
        "betas": (0.9, 0.999),
        "eps": 1e-8,
        "weight_decay": 0,
    },
    "SGD": {
        "lr": 1e-2,
        "momentum": 0.9,
        "weight_decay": 0,
    }
}
TRAIN_MAX_ITERATIONS: int = 200
LOSS_ALPHA_E: float = 1.0
LOSS_BETA_F: float = 1.0
EARLY_STOPPING_ENABLED: bool = True
EARLY_STOPPING_MONITOR: str = "loss"
EARLY_STOPPING_PATIENCE: int = 10
EARLY_STOPPING_MIN_DELTA: float = 1e-5
EARLY_STOPPING_TARGET_VALUE: Optional[float] = None
EARLY_STOPPING_MODE: str = "min"

# ------------------------------------------------------------------
# Plotting Configuration
# ------------------------------------------------------------------
PLOT_DPI: int = 300
PLOT_ENERGY_SCATTER_TRAIN_FILENAME: str = "energy_scatter_train.png"
PLOT_RMSE_ENERGY_TRAIN_FILENAME: str = "rmse_energy_vs_iter_train.png"
PLOT_RMSE_FORCE_TRAIN_FILENAME: str = "rmse_force_vs_iter_train.png"
PLOT_ENERGY_VS_STRUCT_TRAIN_INFER_FILENAME: str = "energy_vs_structure_train_infer.png"
PLOT_ENERGY_SCATTER_TEST_INFER_FILENAME: str = "energy_scatter_infer_test.png"
PLOT_ENERGY_VS_STRUCT_TEST_INFER_FILENAME: str = "energy_vs_structure_test_infer.png"
PLOT_FORCE_COMPONENTS_SCATTER_TEST_INFER_FILENAME: str = "force_components_scatter_infer_test.png"
PLOT_FORCE_ERROR_HISTOGRAM_TEST_INFER_FILENAME: str = "force_error_histogram_infer_test.png"