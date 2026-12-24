# %% [markdown]
#  # Tái tạo nghiên cứu: *Mapping Images into Ordinal Networks* (Pessa & Ribeiro, PRE 2020) & Ứng dụng Thực tế
# 
# 
# 
#  **Cấu trúc Notebook:**
# 
#  - **Nhánh 1 — Replication (Tái tạo bài báo):**
# 
#    - **Cell 0–1:** Giai đoạn 0 — Cấu hình thí nghiệm, quản lý seed và manifest.
# 
#    - **Cell 2:** Giai đoạn 1 & 2 — Thuật toán Symbolization 2D, xây dựng Ordinal Network, các độ đo cốt lõi và **10 Unit Tests bắt buộc**.
# 
#    - **Cell 3:** Giai đoạn 3 — Ràng buộc liên kết (*Connectivity Constraints*: 24 đỉnh, 416 cạnh cho $2\times 2$).
# 
#    - **Cell 4:** Giai đoạn 4 — Mạng thứ tự ngẫu nhiên giải tích (*Analytic Random Ordinal Network*) & kiểm chứng hội tụ thực nghiệm.
# 
#    - **Cell 5:** Giai đoạn 5 — Họa tiết tuần hoàn bị ngẫu nhiên hóa (*Noisy-Periodic Ornaments*, Hình 2).
# 
#    - **Cell 6:** Giai đoạn 6 — Bề mặt chuyển động Brown phân số (*Fractional Brownian Landscapes*, Hình 3).
# 
#    - **Cell 7:** Giai đoạn 7 — Mô hình Ising 2D và chuyển pha tại $T_r = 1$ (*Ising Surfaces*, Hình 4).
# 
#    - **Cell 8:** Giai đoạn 8 — Cơ sở dữ liệu kết cấu *Normalized Brodatz* (112 ảnh, Hình 5).
# 
#    - **Cell 9:** Giai đoạn 9 — So sánh với *GLCM*, phân loại (Task A & B) và độ bền vững trước nhiễu (Hình 6).

# %%
# ==============================================================================
# CELL 0: CÀI ĐẶT THƯ VIỆN & KHỞI TẠO MÔI TRƯỜNG (GIAI ĐOẠN 0)
# ==============================================================================
# Bỏ dấu # ở dòng dưới nếu chạy lần đầu trên môi trường mới / Google Colab:
%pip install -q numpy scipy networkx scikit-image scikit-learn matplotlib pandas pillow tqdm torch nbformat

import os
import io
import sys
import ssl
import json
import time
import math
import tarfile
import zipfile
import hashlib
import platform
import urllib.request
from pathlib import Path
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor

# Tránh xung đột đa luồng khi chạy song song với joblib
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
import torch
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from scipy.stats import kurtosis
from skimage.feature import graycomatrix, graycoprops
from skimage.filters import gaussian
from joblib import Parallel, delayed
from tqdm.auto import tqdm

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.model_selection import (
    StratifiedKFold,
    GridSearchCV,
    cross_val_score,
    cross_val_predict,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
from matplotlib.patches import Circle, FancyArrowPatch
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.base import BaseEstimator, TransformerMixin

# Cấu hình toàn cục
CONFIG = {
    "run_id": datetime.now(timezone.utc).strftime("run_%Y%m%d_%H%M%S"),
    "seed": 42,
    "dx": 2,
    "dy": 2,
    "ornaments": {"size": 250, "n_samples": 100},
    "fbm": {"size": 256, "n_samples": 100, "n_bands": 64},
    "ising": {"size": 250, "n_samples": 10, "n_eq": 2000, "n_steps": 30000},
    "classification": {
        "fbm_per_h": 100,
        "ising_per_cls": 1000,
        "cv_folds": 10,
        "k_grid": [1, 3, 5, 7, 9, 11, 15, 21],
    },
    "paths": {
        "data": Path("./data"),
        "outputs": Path("./outputs"),
        "figures": Path("./outputs/figures"),
        "tables": Path("./outputs/tables"),
        "logs": Path("./outputs/logs"),
        "reports": Path("./outputs/reports"),
    },
}

for p in CONFIG["paths"].values():
    p.mkdir(parents=True, exist_ok=True)


def save_manifest(experiment_name: str, metadata: dict):
    record = {
        "experiment_name": experiment_name,
        "run_id": CONFIG["run_id"],
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "cuda_available": torch.cuda.is_available(),
        **metadata,
    }
    out_file = CONFIG["paths"]["logs"] / f"{experiment_name}_manifest.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2, ensure_ascii=False, default=str)
    return out_file


print(f"Run ID: {CONFIG['run_id']} | Python {sys.version.split()[0]}")
print(f"Thiết bị tính toán: {'GPU - ' + torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")


# %% [markdown]
#  ## Giai đoạn 1 & 2: Thuật toán Symbolization 2D, Ordinal Network & Các chỉ số cốt lõi
# 
# 
# 
#  - **Quy ước làm phẳng (Flattening):** Duyệt theo hàng (*row-major*), chuẩn xác với Công thức (2)–(3) của Pessa & Ribeiro (2020).
# 
#  - **Xử lý giá trị bằng nhau (Tie handling):** Dùng sắp xếp ổn định (`kind="mergesort"`), giữ nguyên thứ tự xuất hiện ban đầu ($r_{j-1} < r_j$ nếu $\tilde{y}_{r_{j-1}} = \tilde{y}_{r_j}$), tuyệt đối không thêm nhiễu phá vỡ tie trong nhánh Replication.
# 
#  - **Trọng số cạnh:** $p_{ij} = \frac{\text{số chuyển tiếp } \Pi_i \to \Pi_j}{2n_xn_y - n_x - n_y}$ (Công thức 6).
# 
#  - **Độ đo cốt lõi:** Gini index $G$ (Công thức 11), Global Node Entropy $H_{\mathrm{GN}}$ (Công thức 7–8), và Average Weighted Shortest Path $\langle l \rangle$ (Mục III.C).

# %%
# ==============================================================================
# CELL 2: LÕI THUẬT TOÁN ORDINAL NETWORK 2D, ĐỘ ĐO & UNIT TESTS (GIAI ĐOẠN 1 & 2)
# ==============================================================================

def image_to_ordinal_network(image, dx=2, dy=2, direction="both", return_array=False):
    """
    Cài đặt tham chiếu đầy đủ (dùng NetworkX) ánh xạ mảng 2D thành Ordinal Network.
    Nhất quán tuyệt đối với quy ước (Nx, Ny) và (dx, dy) của Pessa & Ribeiro (2020).
    """
    img = np.asarray(image, dtype=np.float64)
    if img.ndim != 2:
        raise ValueError("Đầu vào bắt buộc phải là mảng 2D.")
    Nx, Ny = img.shape
    if Nx < dx or Ny < dy:
        raise ValueError(f"Kích thước ảnh ({Nx}x{Ny}) nhỏ hơn cửa sổ ({dx}x{dy}).")

    nx_sym = Nx - dx + 1
    ny_sym = Ny - dy + 1

    windows = sliding_window_view(img, (dx, dy))
    flat_windows = windows.reshape(nx_sym * ny_sym, dx * dy)

    # Stable sort giữ nguyên thứ tự xuất hiện nếu giá trị bằng nhau (tie policy)
    perms = np.argsort(flat_windows, axis=1, kind="mergesort")
    sym_labels = np.array(["".join(map(str, p)) for p in perms]).reshape(nx_sym, ny_sym)

    transitions = []
    if direction in ("both", "horizontal"):
        transitions.extend(zip(sym_labels[:, :-1].ravel(), sym_labels[:, 1:].ravel()))
    if direction in ("both", "vertical"):
        transitions.extend(zip(sym_labels[:-1, :].ravel(), sym_labels[1:, :].ravel()))

    total_transitions = len(transitions)
    G = nx.DiGraph()
    for sym in np.unique(sym_labels):
        G.add_node(str(sym))

    edge_counts = {}
    for u, v in transitions:
        pair = (str(u), str(v))
        edge_counts[pair] = edge_counts.get(pair, 0) + 1

    for (u, v), cnt in edge_counts.items():
        G.add_edge(u, v, weight=cnt / total_transitions)

    if return_array:
        return G, sym_labels
    return G


def fast_ordinal_matrix(image, dx=2, dy=2, direction="both"):
    """
    Phiên bản vector hóa tốc độ cao dùng mã hóa Lehmer (hệ cơ số giai thừa).
    Trả về ma trận kề có trọng số W kích thước (n_nodes, n_nodes) theo thứ tự từ điển chuẩn.
    """
    img = np.asarray(image, dtype=np.float64)
    Nx, Ny = img.shape
    nx_sym = Nx - dx + 1
    ny_sym = Ny - dy + 1
    n_elem = dx * dy

    windows = sliding_window_view(img, (dx, dy))
    flat = windows.reshape(-1, n_elem)

    # Tính thứ hạng (rank) của từng phần tử trong cửa sổ (stable)
    order = np.argsort(flat, axis=-1, kind="mergesort")
    ranks = np.empty_like(order)
    np.put_along_axis(ranks, order, np.arange(n_elem), axis=-1)

    # Chuyển hoán vị sang chỉ số nguyên duy nhất [0 .. n_elem! - 1]
    symbols = np.zeros(len(flat), dtype=np.int64)
    fact = math.factorial(n_elem - 1)
    n_nodes = fact * n_elem
    for i in range(n_elem - 1):
        smaller_right = np.sum(ranks[:, i + 1 :] < ranks[:, i : i + 1], axis=-1)
        symbols += smaller_right * fact
        fact //= (n_elem - 1 - i)

    symbols = symbols.reshape(nx_sym, ny_sym)
    u_list, v_list = [], []
    if direction in ("both", "horizontal"):
        u_list.append(symbols[:, :-1].ravel())
        v_list.append(symbols[:, 1:].ravel())
    if direction in ("both", "vertical"):
        u_list.append(symbols[:-1, :].ravel())
        v_list.append(symbols[1:, :].ravel())

    u = np.concatenate(u_list)
    v = np.concatenate(v_list)
    counts_1d = np.bincount(u * n_nodes + v, minlength=n_nodes * n_nodes)
    W = counts_1d.reshape(n_nodes, n_nodes).astype(np.float64)
    total = W.sum()
    if total > 0:
        W /= total
    return W


def compute_metrics_from_matrix(W, compute_asp=True, compute_extended=False):
    """
    Tính các chỉ số mạng từ ma trận kề có trọng số W:
    - gini: Chỉ số Gini trên tập cạnh tồn tại (w > 0), Công thức (11)
    - H_gn: Global Node Entropy, Công thức (7)-(8)
    - avg_shortest_path: Đường đi ngắn nhất có trọng số trung bình <l> (Mục III.C)
    - (Tùy chọn) strength_variance, strength_kurtosis, weighted_transitivity (Mục III.G)
    """
    w_nz = W[W > 0]
    if len(w_nz) == 0:
        res = {"gini": 0.0, "H_gn": 0.0, "avg_shortest_path": 0.0}
        if compute_extended:
            res.update({"strength_variance": 0.0, "strength_kurtosis": 0.0, "weighted_transitivity": 0.0})
        return res

    # 1. Gini index (Eq. 11)
    w_sorted = np.sort(w_nz)
    n_e = len(w_sorted)
    gini = float(np.sum((2 * np.arange(1, n_e + 1) - n_e - 1) * w_sorted) / (n_e * np.sum(w_sorted)))

    # 2. Global Node Entropy H_GN (Eqs. 7 & 8)
    in_strength = W.sum(axis=0)
    in_sum = in_strength.sum()
    p_in = in_strength / in_sum if in_sum > 0 else in_strength

    out_strength = W.sum(axis=1)
    active_out = out_strength > 0
    P_cond = W[active_out] / out_strength[active_out, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        node_ent = -np.nansum(np.where(P_cond > 0, P_cond * np.log2(P_cond), 0.0), axis=1)
    H_gn = float(np.sum(p_in[active_out] * node_ent))

    # 3. Average weighted shortest path <l>
    asp = 0.0
    if compute_asp:
        present = (in_strength + out_strength) > 0
        n_act = int(present.sum())
        if n_act > 1:
            W_sub = csr_matrix(W[np.ix_(present, present)])
            dist = shortest_path(W_sub, method="D", directed=True, unweighted=False)
            np.fill_diagonal(dist, np.inf)
            finite = np.isfinite(dist)
            asp = float(dist[finite].sum() / (n_act * (n_act - 1))) if np.any(finite) else 0.0

    res = {"gini": gini, "H_gn": H_gn, "avg_shortest_path": asp}

    if compute_extended:
        s_var = float(np.var(in_strength))
        s_kurt = float(kurtosis(in_strength, fisher=True, bias=False)) if np.std(in_strength) > 0 else 0.0
        W_undir = W + W.T
        np.fill_diagonal(W_undir, 0.0)
        G_u = nx.from_numpy_array(W_undir)
        w_trans = float(nx.average_clustering(G_u, weight="weight"))
        res.update({
            "strength_variance": s_var,
            "strength_kurtosis": s_kurt,
            "weighted_transitivity": w_trans,
        })

    return res


def run_unit_tests():
    # Test 1 & 2: Ví dụ trong bài báo [[4,5],[2,2]] -> (2,3,0,1) và xử lý tie ổn định
    G_tie, sym_tie = image_to_ordinal_network(np.array([[4, 5], [2, 2]]), dx=2, dy=2, return_array=True)
    assert sym_tie[0, 0] == "2301", f"Sai quy tắc tie: nhận {sym_tie[0, 0]}, kỳ vọng 2301"

    # Test 3, 4, 5, 7, 8, 9: Hình 1 trong bài báo (ma trận 3x4 -> symbolic array 2x3)
    fig1_data = np.array([[3, 8, 1, 4], [2, 1, 4, 5], [6, 7, 5, 6]])
    G_fig1, sym_fig1 = image_to_ordinal_network(fig1_data, dx=2, dy=2, return_array=True)
    assert sym_fig1.shape == (2, 3), f"Sai kích thước symbolic array: {sym_fig1.shape}"
    expected_sym = np.array([["3201", "1230", "0123"], ["1023", "0132", "0123"]])
    assert np.array_equal(sym_fig1, expected_sym), f"Sai mảng ký hiệu Hình 1c:\n{sym_fig1}"
    assert G_fig1.number_of_nodes() == 5 and G_fig1.number_of_edges() == 7
    assert G_fig1.has_edge("0123", "0123"), "Thiếu self-loop tại nút 0123"
    assert not G_fig1.has_edge("3201", "0132"), "Lỗi: xuất hiện cạnh chéo bị cấm"
    assert not G_fig1.has_edge("1230", "3201"), "Lỗi: tự sinh cạnh ngược"
    assert np.isclose(sum(d["weight"] for _, _, d in G_fig1.edges(data=True)), 1.0)

    # Test 6 & 10: Đối chiếu NetworkX vs Vectorized Lehmer trên ảnh ngẫu nhiên
    rng = np.random.default_rng(123)
    test_img = rng.random((40, 50))
    G_ref = image_to_ordinal_network(test_img, dx=2, dy=2)
    W_fast = fast_ordinal_matrix(test_img, dx=2, dy=2)
    assert np.isclose(W_fast.sum(), 1.0)
    assert int((W_fast > 0).sum()) == G_ref.number_of_edges()

    m_fast = compute_metrics_from_matrix(W_fast)
    for k, v in m_fast.items():
        assert np.isfinite(v), f"Metric {k} bị NaN/Inf!"
    print("ĐẠT 10/10 UNIT TESTS BẮT BUỘC (Symbolization, Tie Policy, Edge Weights & Metrics).")


run_unit_tests()


# %%
# CELL 2B (TÙY CHỌN): MINH HỌA TRỰC QUAN HÌNH 1 (a, c, e) TRONG BÀI BÁO
fig1_data = np.array([
    [3, 8, 1, 4],
    [2, 1, 4, 5],
    [6, 7, 5, 6]
])

G_fig1, sym_fig1 = image_to_ordinal_network(fig1_data, dx=2, dy=2, return_array=True)
print("Mảng ký hiệu Hình 1(c):")
print(sym_fig1)
print(f"\nSố đỉnh: {G_fig1.number_of_nodes()} | Số cạnh: {G_fig1.number_of_edges()}")
print("Danh sách cạnh có hướng:", [(u, v, round(d["weight"], 4)) for u, v, d in G_fig1.edges(data=True)])

# Bố cục cố định khớp màu và vị trí gần giống Hình 1(e)
pos_fig1 = {
    "3201": (1.0, 0.2),
    "1230": (0.2, 0.8),
    "0123": (-0.8, 0.3),
    "0132": (-0.2, -0.7),
    "1023": (0.7, -0.6),
}
node_colors = {
    "3201": "#f6ad55",
    "1230": "#faf089",
    "0123": "#63b3ed",
    "0132": "#cbd5e0",
    "1023": "#68d391",
}

fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))

# (a) Mảng dữ liệu gốc 3x4
axes[0].imshow(fig1_data, cmap="Blues", alpha=0.25)
for i in range(fig1_data.shape[0]):
    for j in range(fig1_data.shape[1]):
        axes[0].text(j, i, str(fig1_data[i, j]), ha="center", va="center", fontsize=14, fontweight="bold")
axes[0].set_xticks([]); axes[0].set_yticks([])
axes[0].set_title("(a) Array of data (3×4)")

# (c) Mảng ký hiệu 2x3
axes[1].imshow(np.zeros_like(sym_fig1, dtype=int), cmap="Greys", alpha=0.05)
for i in range(sym_fig1.shape[0]):
    for j in range(sym_fig1.shape[1]):
        s = sym_fig1[i, j]
        axes[1].text(
            j, i, s, ha="center", va="center", fontsize=11, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.35", facecolor=node_colors[s], edgecolor="#333333")
        )
axes[1].set_xlim(-0.6, 2.6); axes[1].set_ylim(1.6, -0.6)
axes[1].set_xticks([]); axes[1].set_yticks([])
axes[1].set_title("(c) Symbolic array (2×3)")

# (e) Đồ thị Ordinal Network
ax = axes[2]
for u, v in G_fig1.edges():
    if u == v:
        cx, cy = pos_fig1[u]
        ax.add_patch(Circle((cx - 0.22, cy + 0.22), 0.16, fill=False, edgecolor="#111111", lw=1.6, zorder=1))
    else:
        ax.add_patch(FancyArrowPatch(
            pos_fig1[u], pos_fig1[v],
            connectionstyle="arc3,rad=0.18",
            arrowstyle="-|>,head_length=5,head_width=3",
            shrinkA=22, shrinkB=22, linewidth=1.5, color="#111111", zorder=1
        ))

for node, (x, y) in pos_fig1.items():
    ax.add_patch(Circle((x, y), 0.22, facecolor=node_colors[node], edgecolor="#111111", lw=1.2, zorder=2))
    ax.text(x, y, node, ha="center", va="center", fontsize=9.5, fontweight="bold", zorder=3)

ax.set_xlim(-1.35, 1.35); ax.set_ylim(-1.1, 1.2)
ax.set_aspect("equal"); ax.axis("off")
ax.set_title("(e) Ordinal network (5 nodes, 7 edges)")

plt.tight_layout()
plt.savefig(CONFIG["paths"]["figures"] / "fig1_walkthrough.png", dpi=300, bbox_inches="tight")
plt.show()

# %% [markdown]
#  ## Giai đoạn 3: Ràng buộc liên kết (*Connectivity Constraints* — Mục III.A)
# 
# 
# 
#  Do hai cửa sổ trượt kế cận chia sẻ các phần tử biên (2 phần tử với $d_x=d_y=2$), thứ tự tương đối của các phần tử dùng chung phải được bảo toàn. Điều này cấm nhiều cạnh tồn tại ngay cả khi dữ liệu hoàn toàn ngẫu nhiên, khiến mạng thứ tự ngẫu nhiên không phải là đồ thị ngẫu nhiên Erdős–Rényi.

# %%
# ==============================================================================
# CELL 3: PHÂN TÍCH RÀNG BUỘC LIÊN KẾT (GIAI ĐOẠN 3 - MỤC III.A)
# ==============================================================================
from itertools import permutations

def analyze_connectivity_constraints(dx=2, dy=2):
    """
    Tính chính xác tập lân cận ngang, lân cận dọc hợp lệ và tổng số cạnh tối đa
    cho kích thước cửa sổ (dx, dy) theo Mục III.A của bài báo.
    """
    n_elem = dx * dy
    all_perms = list(permutations(range(n_elem)))
    perm_to_idx = {p: i for i, p in enumerate(all_perms)}
    n_nodes = len(all_perms)

    # Vị trí các phần tử dùng chung trong cửa sổ gốc và cửa sổ kế cận (row-major)
    # Ngang: cột (1..dy-1) của w1 trùng với cột (0..dy-2) của w2
    h_shared_src = [r * dy + c for r in range(dx) for c in range(1, dy)]
    h_shared_dst = [r * dy + c for r in range(dx) for c in range(0, dy - 1)]

    # Dọc: hàng (1..dx-1) của w1 trùng với hàng (0..dx-2) của w2
    v_shared_src = [r * dy + c for r in range(1, dx) for c in range(dy)]
    v_shared_dst = [r * dy + c for r in range(0, dx - 1) for c in range(dy)]

    def relative_order(perm, subset):
        pos_in_perm = {val: rank for rank, val in enumerate(perm)}
        return tuple(sorted(range(len(subset)), key=lambda k: pos_in_perm[subset[k]]))

    h_groups = {}
    v_groups = {}
    for idx, p in enumerate(all_perms):
        h_groups.setdefault(relative_order(p, h_shared_dst), []).append(idx)
        v_groups.setdefault(relative_order(p, v_shared_dst), []).append(idx)

    adj_allowed = np.zeros((n_nodes, n_nodes), dtype=int)
    h_counts, v_counts, union_counts = [], [], []

    for idx, p in enumerate(all_perms):
        h_succ = h_groups[relative_order(p, h_shared_src)]
        v_succ = v_groups[relative_order(p, v_shared_src)]
        union_succ = sorted(set(h_succ) | set(v_succ))
        adj_allowed[idx, union_succ] = 1
        h_counts.append(len(h_succ))
        v_counts.append(len(v_succ))
        union_counts.append(len(union_succ))

    return {
        "n_nodes": n_nodes,
        "h_neighbors_per_node": h_counts[0],
        "v_neighbors_per_node": v_counts[0],
        "max_total_edges": int(adj_allowed.sum()),
        "out_degrees": dict(zip(["".join(map(str, p)) for p in all_perms], union_counts)),
        "adj_matrix": adj_allowed,
        "labels": ["".join(map(str, p)) for p in all_perms],
    }


conn_2x2 = analyze_connectivity_constraints(2, 2)
conn_3x2 = analyze_connectivity_constraints(3, 2)

print(f"Cửa sổ 2x2: {conn_2x2['n_nodes']} đỉnh | Ngang: {conn_2x2['h_neighbors_per_node']} | "
      f"Dọc: {conn_2x2['v_neighbors_per_node']} | Tổng cạnh tối đa: {conn_2x2['max_total_edges']} (Bài báo: 416)")
print(f"  -> Bậc ra tối đa của (0,1,2,3): {conn_2x2['out_degrees']['0123']} (Bài báo: 16)")
print(f"  -> Bậc ra tối đa của (0,1,3,2): {conn_2x2['out_degrees']['0132']} (Bài báo: 20)")
print(f"Cửa sổ 3x2: {conn_3x2['n_nodes']} đỉnh | Ngang: {conn_3x2['h_neighbors_per_node']} | "
      f"Dọc: {conn_3x2['v_neighbors_per_node']} | Tổng cạnh tối đa: {conn_3x2['max_total_edges']:,} (Bài báo: 104,184)")

assert conn_2x2["n_nodes"] == 24 and conn_2x2["max_total_edges"] == 416
assert conn_3x2["n_nodes"] == 720 and conn_3x2["max_total_edges"] == 104184

fig, ax = plt.subplots(figsize=(6.2, 5.5))
ax.imshow(conn_2x2["adj_matrix"], cmap="Greys", interpolation="nearest")
ax.set_xticks(range(24))
ax.set_yticks(range(24))
ax.set_xticklabels(conn_2x2["labels"], rotation=90, fontsize=7.5)
ax.set_yticklabels(conn_2x2["labels"], fontsize=7.5)
ax.set_title("Ma trận liên kết hợp lệ (24 đỉnh, 416/576 cạnh được phép — $d_x=d_y=2$)", fontsize=10.5)
ax.set_xlabel("Đỉnh đích $\\Pi_j$")
ax.set_ylabel("Đỉnh nguồn $\\Pi_i$")
plt.tight_layout()
plt.savefig(CONFIG["paths"]["figures"] / "stage3_connectivity_2x2.png", dpi=300)
plt.show()

save_manifest("stage3_connectivity", {
    "nodes_2x2": conn_2x2["n_nodes"],
    "edges_2x2": conn_2x2["max_total_edges"],
    "nodes_3x2": conn_3x2["n_nodes"],
    "edges_3x2": conn_3x2["max_total_edges"],
})


# %%
# CELL 3B: HÌNH MINH HỌA RÀNG BUỘC LIÊN KẾT ĐỂ ĐƯA VÀO SLIDE
from matplotlib.patches import Rectangle

fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), gridspec_kw={"width_ratios": [1.15, 1.0]})

# ------------------------------------------------------------------
# (a) Sơ đồ 2 cửa sổ chồng lấn dùng đúng ví dụ Mục III.A của bài báo
# ------------------------------------------------------------------
ax = axes[0]
labels_3x3 = [
    [r"$y_1^1$", r"$y_1^2$", r"$y_1^3$"],
    [r"$y_2^1$", r"$y_2^2$", r"$y_2^3$"],
    [r"$y_3^1$", r"$y_3^2$", r"$y_3^3$"],
]

# Vẽ lưới 3x3
for r in range(3):
    for c in range(3):
        ax.add_patch(Rectangle((c, 2 - r), 1, 1, facecolor="#f7fafc", edgecolor="#a0aec0", lw=1.2))
        ax.text(c + 0.5, 2.5 - r, labels_3x3[r][c], ha="center", va="center", fontsize=13, color="#2d3748")

# Tô màu các pixel dùng chung
# Chung ngang: y1^2, y2^2 (cột 1, hàng 0-1)
ax.add_patch(Rectangle((1, 1), 1, 2, facecolor="#bee3f8", edgecolor="none", alpha=0.65, zorder=0))
# Chung dọc: y2^1, y2^2 (hàng 1, cột 0-1)
ax.add_patch(Rectangle((0, 1), 2, 1, facecolor="#feebc8", edgecolor="none", alpha=0.55, zorder=0))
# Ô giao cả hai: y2^2
ax.add_patch(Rectangle((1, 1), 1, 1, facecolor="#d6bcfa", edgecolor="none", alpha=0.55, zorder=0))

# Viền 3 cửa sổ 2x2
ax.add_patch(Rectangle((0.02, 1.02), 1.96, 1.96, fill=False, edgecolor="#1a202c", lw=2.8, linestyle="-", label=r"$w_1^1$ gốc: $\pi_1^1 = (2,1,3,0)$"))
ax.add_patch(Rectangle((1.05, 1.05), 1.90, 1.90, fill=False, edgecolor="#2b6cb0", lw=2.4, linestyle="--", label=r"$w_1^2$ ngang (chung $y_1^2 < y_2^2$) → tối đa 12"))
ax.add_patch(Rectangle((0.05, 0.05), 1.90, 1.90, fill=False, edgecolor="#c05621", lw=2.4, linestyle=":", label=r"$w_2^1$ dọc (chung $y_2^1 < y_2^2$) → tối đa 12"))

ax.set_xlim(-0.2, 3.2)
ax.set_ylim(-0.35, 3.2)
ax.set_aspect("equal")
ax.axis("off")
ax.set_title("(a) Cơ chế cấm cạnh do cửa sổ 2×2 chồng lấn", fontsize=12, fontweight="bold", pad=10)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.04), frameon=True, facecolor="white", fontsize=9.2)

# ------------------------------------------------------------------
# (b) Bậc ra tối đa của 24 đỉnh (chỉ rõ đỉnh 0123=16 và 0132=20)
# ------------------------------------------------------------------
ax2 = axes[1]
node_labels = list(conn_2x2["out_degrees"].keys())
out_degs = list(conn_2x2["out_degrees"].values())

bar_colors = []
for lbl in node_labels:
    if lbl == "0123":
        bar_colors.append("#e53e3e")   # đỏ: 16 cạnh
    elif lbl == "0132":
        bar_colors.append("#2b6cb0")   # xanh: 20 cạnh
    else:
        bar_colors.append("#a0aec0")

ax2.bar(range(24), out_degs, color=bar_colors, edgecolor="#2d3748", lw=0.6)
ax2.axhline(24, color="black", linestyle="--", lw=1.2, label="Đồ thị đầy đủ (24 cạnh/đỉnh)")

# Đánh dấu 2 ví dụ trong bài báo
i_0123 = node_labels.index("0123")
i_0132 = node_labels.index("0132")
ax2.annotate("0123\n(16 cạnh)", xy=(i_0123, 16), xytext=(i_0123 + 0.3, 19.5),
             arrowprops=dict(arrowstyle="->", color="#e53e3e"), color="#e53e3e", fontsize=8.5, fontweight="bold")
ax2.annotate("0132\n(20 cạnh)", xy=(i_0132, 20), xytext=(i_0132 + 1.8, 22.0),
             arrowprops=dict(arrowstyle="->", color="#2b6cb0"), color="#2b6cb0", fontsize=8.5, fontweight="bold")

ax2.set_xticks(range(24))
ax2.set_xticklabels(node_labels, rotation=90, fontsize=7.5)
ax2.set_ylim(0, 26)
ax2.set_ylabel("Số cạnh ra hợp lệ tối đa (Out-degree)")
ax2.set_xlabel("24 hoán vị có thể có ($d_x = d_y = 2$)")
ax2.set_title("(b) Tổng toàn mạng: 416 / 576 cạnh hợp lệ (160 bị cấm)", fontsize=12, fontweight="bold", pad=10)
ax2.legend(loc="lower right", frameon=True, fontsize=8.8)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)

plt.tight_layout()
plt.savefig(CONFIG["paths"]["figures"] / "stage3_slide_explainer.png", dpi=300, bbox_inches="tight")
plt.show()

# %% [markdown]
#  ## Giai đoạn 4: Mạng thứ tự ngẫu nhiên giải tích (*Random Ordinal Network* — Mục III.B)
# 
# 
# 
#  Với dữ liệu ngẫu nhiên liên tục và $d_x=d_y=2$, xét 6 biến ngẫu nhiên liên tục trên 2 cửa sổ kề ngang ($2\times 3$) và 2 cửa sổ kề dọc ($3\times 2$). Tất cả $6! = 720$ thứ tự biên độ đều đồng xác suất (30 bất đẳng thức cho mỗi đỉnh nguồn theo mỗi hướng, tổng 60 bất đẳng thức/đỉnh). Từ đó ta tính chính xác ma trận xác suất chuyển tiếp $W_{\mathrm{rand}}$ và 3 chỉ số chuẩn làm đường tham chiếu cho toàn bộ bài báo.

# %%
# ==============================================================================
# CELL 4: BỘ GIẢI GIẢI TÍCH RANDOM ORDINAL NETWORK & KIỂM CHỨNG HỘI TỤ (GIAI ĐOẠN 4)
# ==============================================================================

def build_analytic_random_network_2x2():
    """
    Tính chính xác tuyệt đối ma trận trọng số W_rand (24x24) của Random Ordinal Network
    theo Mục III.B (Công thức 9-10) của Pessa & Ribeiro (2020).
    """
    all_perms = list(permutations(range(4)))
    perm_to_idx = {p: i for i, p in enumerate(all_perms)}
    W_counts = np.zeros((24, 24), dtype=np.float64)

    # 1. Chuyển tiếp ngang: lưới 2x3 có 6 phần tử [0,1,2; 3,4,5]
    # Cửa sổ trái w11 = [0, 1, 3, 4]; cửa sổ phải w12 = [1, 2, 4, 5]
    h_left = (0, 1, 3, 4)
    h_right = (1, 2, 4, 5)

    # 2. Chuyển tiếp dọc: lưới 3x2 có 6 phần tử [0,1; 2,3; 4,5]
    # Cửa sổ trên w11 = [0, 1, 2, 3]; cửa sổ dưới w21 = [2, 3, 4, 5]
    v_top = (0, 1, 2, 3)
    v_bot = (2, 3, 4, 5)

    for order6 in permutations(range(6)):
        # order6[r] là vị trí (0..5) có giá trị nhỏ thứ r
        rank_of = [0] * 6
        for r, pos in enumerate(order6):
            rank_of[pos] = r

        # Ngang
        p_src_h = tuple(sorted(range(4), key=lambda k: rank_of[h_left[k]]))
        p_dst_h = tuple(sorted(range(4), key=lambda k: rank_of[h_right[k]]))
        W_counts[perm_to_idx[p_src_h], perm_to_idx[p_dst_h]] += 1.0

        # Dọc
        p_src_v = tuple(sorted(range(4), key=lambda k: rank_of[v_top[k]]))
        p_dst_v = tuple(sorted(range(4), key=lambda k: rank_of[v_bot[k]]))
        W_counts[perm_to_idx[p_src_v], perm_to_idx[p_dst_v]] += 1.0

    # Chuẩn hóa cấp đỉnh (chia 60) và cấp mạng (chia 24) => tổng chia 1440
    W_rand = W_counts / W_counts.sum()
    return W_rand


W_RAND_EXACT = build_analytic_random_network_2x2()
RAND_REF = compute_metrics_from_matrix(W_RAND_EXACT, compute_asp=True, compute_extended=True)

assert int((W_RAND_EXACT > 0).sum()) == 416, "Số cạnh khác 0 của mạng ngẫu nhiên phải bằng 416!"
assert np.allclose(W_RAND_EXACT.sum(axis=1), 1.0 / 24.0), "Out-strength mỗi đỉnh phải bằng 1/24!"

print("=== GIÁ TRỊ GIẢI TÍCH CHÍNH XÁC CỦA RANDOM ORDINAL NETWORK (dx=dy=2) ===")
print(f"  Gini index (G)                : {RAND_REF['gini']:.6f}")
print(f"  Global Node Entropy (H_GN)    : {RAND_REF['H_gn']:.6f}")
print(f"  Avg. Weighted Shortest Path   : {RAND_REF['avg_shortest_path']:.6f}")

# Kiểm chứng hội tụ thực nghiệm khi tăng kích thước ảnh ngẫu nhiên L
rng_conv = np.random.default_rng(CONFIG["seed"])
sizes_test = [100, 250, 500, 1000, 2000]
conv_rows = []
for L in sizes_test:
    img_r = rng_conv.random((L, L))
    W_emp = fast_ordinal_matrix(img_r, dx=2, dy=2)
    m_emp = compute_metrics_from_matrix(W_emp)
    max_w_err = float(np.max(np.abs(W_emp - W_RAND_EXACT)))
    conv_rows.append({
        "L": f"{L}x{L}",
        "Gini": m_emp["gini"],
        "H_GN": m_emp["H_gn"],
        "<l>": m_emp["avg_shortest_path"],
        "Max |W_emp - W_exact|": max_w_err,
    })

df_conv = pd.DataFrame(conv_rows)
print("\nKiểm tra hội tụ thực nghiệm về giá trị giải tích:")
print(df_conv.to_string(index=False))

save_manifest("stage4_random_network", {"exact_reference": RAND_REF})


# %% [markdown]
#  ## Giai đoạn 5: Họa tiết tuần hoàn bị ngẫu nhiên hóa (*Noisy-Periodic Ornaments* — Mục III.C, Hình 2)
# 
# 
# 
#  - Ảnh họa tiết sọc chéo tuần hoàn kích thước $250 \times 250$.
# 
#  - Xáo trộn ngẫu nhiên các pixel được chọn với xác suất $p \in \{0.01, 0.05, 0.10, \dots, 1.00\}$ (100 mẫu mỗi mức $p$, kèm kiểm tra $p=0$).
# 
#  - Vẽ trực quan hóa mạng tại $p \in \{0, 0.25, 0.50, 0.75, 1.00\}$ (Hình 2a–b) và đường cong $G, H_{\mathrm{GN}}, \langle l \rangle$ đối chiếu với đường tham chiếu giải tích `RAND_REF` (Hình 2c–e).

# %%
# ==============================================================================
# CELL 5: THÍ NGHIỆM NOISY-PERIODIC ORNAMENTS (GIAI ĐOẠN 5 - TÁI TẠO HÌNH 2)
# ==============================================================================

def create_periodic_ornament(size=250, period=47.3):
    """Tạo ảnh họa tiết sọc chéo tuần hoàn chuẩn hóa 8-bit giống Hình 2(a)."""
    yy, xx = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
    return np.round(127.5 * (1.0 + np.sin(2.0 * np.pi * (xx - yy) / period))).astype(np.uint8)


def shuffle_pixels_with_prob(img, p, rng):
    """Xáo trộn vị trí các pixel được chọn độc lập với xác suất p (Mục III.C)."""
    if p <= 0.0:
        return img.copy()
    flat = img.ravel().copy()
    mask = rng.random(flat.size) < p
    idx = np.where(mask)[0]
    if idx.size > 1:
        shuffled = flat[idx].copy()
        rng.shuffle(shuffled)
        flat[idx] = shuffled
    return flat.reshape(img.shape)


def draw_ordinal_network_paper_style(ax, W, seed=42, subplot_inches=3.8):
    """Vẽ đồ thị Ordinal Network theo phong cách trực quan của Hình 2b, 3b, 4b."""
    all_labels = ["".join(map(str, p)) for p in permutations(range(4))]
    in_strength = W.sum(axis=0)
    active = np.where((in_strength + W.sum(axis=1)) > 0)[0]
    n = len(active)
    W_sub = W[np.ix_(active, active)]
    prob = in_strength[active]
    prob = prob / prob.sum() if prob.sum() > 0 else prob

    R = np.clip(0.024 + 0.35 * (prob ** 0.55), 0.030, 0.33)
    if n == 1:
        P = np.array([[0.0, 0.0]])
    else:
        Gu = nx.Graph()
        Gu.add_nodes_from(range(n))
        for i in range(n):
            for j in range(i + 1, n):
                w_sym = W_sub[i, j] + W_sub[j, i]
                if w_sym > 0:
                    Gu.add_edge(i, j, weight=w_sym ** 0.65)
        sp = nx.spring_layout(Gu, weight="weight", k=1.05 / np.sqrt(n), iterations=300, seed=seed)
        P = np.array([sp[i] for i in range(n)], dtype=np.float64)
        P -= P.mean(0)
        P = P / (np.max(np.linalg.norm(P, axis=1)) + 1e-9) * (0.48 if n <= 6 else 0.72)

        if n > 2 and prob.max() > 0.18:
            ang = np.arctan2(P[:, 1], P[:, 0])
            p_med = np.median(prob)
            dom = np.clip((prob - p_med) / max(prob.max() - p_med, 1e-12), 0.0, 1.0)
            r_rad = np.where(dom > 0.45, 0.24 * (1.0 - dom), 0.66 + 0.16 * (1.0 - dom))
            P = np.c_[np.cos(ang) * r_rad, np.sin(ang) * r_rad]

        margin = 0.032
        for _ in range(250):
            diff = P[:, None, :] - P[None, :, :]
            dist = np.linalg.norm(diff, axis=-1)
            need = R[:, None] + R[None, :] + margin
            np.fill_diagonal(dist, 1.0)
            ov = np.maximum(need - dist, 0.0)
            np.fill_diagonal(ov, 0.0)
            if ov.max() < 1e-4:
                break
            safe_dist = np.where(dist < 1e-6, 1e-6, dist)
            n_ov = (ov > 0).sum(axis=1, keepdims=True)
            P += ((diff / safe_dist[..., None]) * ov[..., None]).sum(axis=1) * (0.45 / np.maximum(n_ov, 1))
            P -= P.mean(0)

    has_loop = np.diag(W_sub) > 0.002
    pad = np.where(has_loop, R * 1.65, R * 1.12)
    extent = max(float(np.max(np.linalg.norm(P, axis=1) + pad)) * 1.06, 1.05)
    ppu = subplot_inches * 72.0 / (2.0 * extent)

    edges = [(i, j, W_sub[i, j]) for i in range(n) for j in range(n) if i != j and W_sub[i, j] > 0]
    edges.sort(key=lambda e: e[2])
    base_alpha = 0.15 if len(edges) > 220 else 0.28
    for i, j, w in edges:
        lw = min(0.38 + 24.0 * (w ** 0.75), 4.2)
        alpha = float(np.clip(base_alpha + 12.0 * (w ** 0.65), base_alpha, 0.92))
        ax.add_patch(FancyArrowPatch(
            P[i], P[j],
            connectionstyle="arc3,rad=0.10",
            arrowstyle="-|>,head_length=2.2,head_width=1.2",
            shrinkA=R[i] * ppu, shrinkB=R[j] * ppu,
            linewidth=lw, color="#3c3c3c", alpha=alpha, zorder=1,
        ))

    for i in range(n):
        w_ii = W_sub[i, i]
        if w_ii > 0.002:
            c = P[i]
            d = c / np.linalg.norm(c) if np.linalg.norm(c) > 1e-6 else np.array([0.707, 0.707])
            lr = np.clip(R[i] * 0.42, 0.030, 0.092)
            ax.add_patch(Circle(
                c + d * (R[i] + lr * 0.25), lr, fill=False, edgecolor="#1a1a1a",
                linewidth=float(np.clip(0.55 + 22.0 * (w_ii ** 0.75), 0.55, 4.8)),
                alpha=float(np.clip(0.35 + 7.0 * w_ii, 0.35, 0.95)), zorder=2,
            ))

    for i, orig_idx in enumerate(active):
        ax.add_patch(Circle(P[i], R[i], facecolor="#8c8c8c", edgecolor="#222222", linewidth=0.70, zorder=3))
        diam_pts = 2.0 * R[i] * ppu
        ax.text(
            *P[i], all_labels[orig_idx], ha="center", va="center",
            fontsize=float(np.clip(0.27 * diam_pts, 2.2, 14.0)),
            fontweight="bold", color="#111111", zorder=4,
        )

    ax.set_xlim(-extent, extent)
    ax.set_ylim(-extent, extent)
    ax.set_aspect("equal")
    ax.axis("off")


# 1. Minh họa Hình 2(a) & 2(b)
base_orn = create_periodic_ornament(CONFIG["ornaments"]["size"])
p_demo = [0.0, 0.25, 0.50, 0.75, 1.00]
rng_orn_demo = np.random.default_rng(CONFIG["seed"])

fig, axes = plt.subplots(2, 5, figsize=(18, 7.2))
for col, p_val in enumerate(p_demo):
    img_p = shuffle_pixels_with_prob(base_orn, p_val, rng_orn_demo)
    axes[0, col].imshow(img_p, cmap="gray", vmin=0, vmax=255)
    axes[0, col].set_title(f"$p = {p_val:.2f}$", fontsize=12)
    axes[0, col].axis("off")

    W_p = fast_ordinal_matrix(img_p, dx=2, dy=2)
    draw_ordinal_network_paper_style(axes[1, col], W_p, seed=10 + col)

axes[0, 0].set_ylabel("(a) Ảnh họa tiết", fontsize=12)
plt.suptitle("[REPLICATION] Hình 2(a)–(b): Sự chuyển đổi sang Random Ordinal Network", fontsize=14, y=0.98)
plt.tight_layout()
plt.savefig(CONFIG["paths"]["figures"] / "fig2ab_ornaments.png", dpi=300, bbox_inches="tight")
plt.show()

# 2. Ensemble 100 mẫu cho p in {0.01, 0.05, 0.10, ..., 1.00} (+ p=0 riêng)
p_grid = np.concatenate([[0.0, 0.01], np.round(np.arange(0.05, 1.01, 0.05), 2)])
n_rep_orn = CONFIG["ornaments"]["n_samples"]
rng_orn = np.random.default_rng(CONFIG["seed"] + 1)

orn_summary = {k: {"mean": [], "std": []} for k in ["gini", "H_gn", "avg_shortest_path"]}
t0 = time.time()
for p_val in p_grid:
    reps = 1 if p_val == 0.0 else n_rep_orn
    imgs_p = [shuffle_pixels_with_prob(base_orn, p_val, rng_orn) for _ in range(reps)]
    m_list = Parallel(n_jobs=-1)(
        delayed(lambda im: compute_metrics_from_matrix(fast_ordinal_matrix(im, 2, 2)))(im)
        for im in imgs_p
    )
    for k in orn_summary:
        arr = np.array([m[k] for m in m_list])
        orn_summary[k]["mean"].append(float(arr.mean()))
        orn_summary[k]["std"].append(float(arr.std()) if p_val > 0 else 0.0)

print(f"Hoàn thành Giai đoạn 5 (Ornaments) trong {time.time() - t0:.1f}s.")

fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.3))
cfg_orn = [
    ("gini", r"Gini index of edge weights, $G$", "#2b6cb0"),
    ("H_gn", r"Global node entropy, $H_{\mathrm{GN}}$", "#4a5568"),
    ("avg_shortest_path", r"Average weighted shortest path, $\langle l \rangle$", "#c05621"),
]
for ax, (key, ylabel, col) in zip(axes, cfg_orn):
    mu = np.array(orn_summary[key]["mean"])
    sd = np.array(orn_summary[key]["std"])
    ax.plot(p_grid, mu, color=col, lw=2)
    ax.fill_between(p_grid, mu - sd, mu + sd, color=col, alpha=0.2)
    ax.axhline(RAND_REF[key], color="black", linestyle="--", label="random ordinal network")
    ax.set_xlabel("Randomization probability, $p$")
    ax.set_ylabel(ylabel)
    ax.legend(frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

plt.suptitle("[REPLICATION] Hình 2(c)–(e): Biến thiên các chỉ số mạng theo xác suất ngẫu nhiên hóa $p$", y=1.02)
plt.tight_layout()
plt.savefig(CONFIG["paths"]["figures"] / "fig2cde_ornaments.png", dpi=300, bbox_inches="tight")
plt.show()

save_manifest("stage5_ornaments", {"p_grid": p_grid.tolist(), "n_samples": n_rep_orn})


# %% [markdown]
#  ## Giai đoạn 6: Bề mặt chuyển động Brown phân số (*Fractional Brownian Landscapes* — Mục III.D, Hình 3)
# 
# 
# 
#  - Sinh bề mặt fBm 2D kích thước $256 \times 256$ bằng phương pháp **Turning Bands** (kết hợp nhúng tuần hoàn Davies–Harte 1D chính xác) cho cả phần minh họa (Hình 3a–b) và phần thống kê 100 mẫu mỗi $h \in \{0.10, 0.15, \dots, 0.90\}$ (Hình 3c–e).
# 
#  - Giữ lại bộ dữ liệu `fbm_dataset` để dùng trực tiếp cho **Bài toán phân loại A** ở Giai đoạn 9.

# %%
# ==============================================================================
# CELL 6: BỀ MẶT FRACTIONAL BROWNIAN MOTION 2D (GIAI ĐOẠN 6 - TÁI TẠO HÌNH 3)
# ==============================================================================

def _exact_1d_fbm(n_points, h, rng):
    """Sinh chuỗi 1D fBm chính xác bằng phương pháp nhúng tuần hoàn Davies-Harte."""
    k = np.arange(n_points + 1, dtype=np.float64)
    gamma = 0.5 * (np.abs(k + 1) ** (2 * h) - 2 * np.abs(k) ** (2 * h) + np.abs(k - 1) ** (2 * h))
    c = np.concatenate([gamma, gamma[-2:0:-1]])
    lam = np.maximum(np.fft.fft(c).real, 0.0)
    w = np.fft.ifft(np.sqrt(lam) * np.fft.fft(rng.standard_normal(len(c)))).real[:n_points]
    return np.cumsum(w)


def generate_fbm_2d(size=256, h=0.5, rng=None, n_bands=64, oversample=4):
    """Sinh bề mặt 2D fBm bằng phương pháp Turning Bands (Yin, 1996 — Ref. [41] bài báo)."""
    if rng is None:
        rng = np.random.default_rng()
    coords = np.arange(size, dtype=np.float64) - (size - 1) / 2.0
    X, Y = np.meshgrid(coords, coords)
    max_radius = np.ceil(size / np.sqrt(2.0)) + 2
    n_1d = int(2 * max_radius * oversample) + 4
    center_1d = n_1d // 2

    angles = np.linspace(0.0, np.pi, n_bands, endpoint=False)
    surface = np.zeros((size, size), dtype=np.float64)
    for theta in angles:
        fbm_1d = _exact_1d_fbm(n_1d, h, rng)
        u = (X * np.cos(theta) + Y * np.sin(theta)) * oversample + center_1d
        idx0 = np.floor(u).astype(int)
        frac = u - idx0
        surface += (1.0 - frac) * fbm_1d[idx0] + frac * fbm_1d[idx0 + 1]

    surface /= np.sqrt(n_bands)
    s_min, s_max = surface.min(), surface.max()
    if s_max > s_min:
        surface = (surface - s_min) / (s_max - s_min)
    return surface


# 1. Minh họa Hình 3(a) & 3(b) bằng đúng Turning Bands 256x256
h_demo = [0.1, 0.3, 0.5, 0.7, 0.9]
rng_fbm_demo = np.random.default_rng(CONFIG["seed"])

fig, axes = plt.subplots(2, 5, figsize=(18, 7.2))
for col, h_val in enumerate(h_demo):
    surf = generate_fbm_2d(CONFIG["fbm"]["size"], h=h_val, rng=rng_fbm_demo, n_bands=CONFIG["fbm"]["n_bands"])
    axes[0, col].imshow(surf, cmap="RdBu_r", vmin=0, vmax=1)
    axes[0, col].set_title(f"$h = {h_val:.1f}$", fontsize=12)
    axes[0, col].axis("off")

    W_h = fast_ordinal_matrix(surf, dx=2, dy=2)
    draw_ordinal_network_paper_style(axes[1, col], W_h, seed=20 + col)

axes[0, 0].set_ylabel("(a) Bề mặt fBm", fontsize=12)
plt.suptitle("[REPLICATION] Hình 3(a)–(b): Bề mặt fBm (Turning Bands) và mạng thứ tự theo chỉ số Hurst $h$", y=0.98)
plt.tight_layout()
plt.savefig(CONFIG["paths"]["figures"] / "fig3ab_fbm.png", dpi=300, bbox_inches="tight")
plt.show()

# 2. Sinh toàn bộ tập dữ liệu fBm (17 lớp x 100 mẫu = 1.700 bề mặt)
H_GRID = np.round(np.arange(0.10, 0.91, 0.05), 2)
n_rep_fbm = CONFIG["fbm"]["n_samples"]
rng_fbm = np.random.default_rng(2024)

t0 = time.time()
fbm_surfaces_by_h = {}
fbm_summary = {k: {"mean": [], "std": []} for k in ["gini", "H_gn", "avg_shortest_path"]}

for h_val in H_GRID:
    surfs = [
        generate_fbm_2d(CONFIG["fbm"]["size"], h=float(h_val), rng=rng_fbm, n_bands=CONFIG["fbm"]["n_bands"])
        for _ in range(n_rep_fbm)
    ]
    fbm_surfaces_by_h[float(h_val)] = surfs
    m_list = Parallel(n_jobs=-1)(
        delayed(lambda im: compute_metrics_from_matrix(fast_ordinal_matrix(im, 2, 2)))(im)
        for im in surfs
    )
    for k in fbm_summary:
        arr = np.array([m[k] for m in m_list])
        fbm_summary[k]["mean"].append(float(arr.mean()))
        fbm_summary[k]["std"].append(float(arr.std()))

print(f"Hoàn thành Giai đoạn 6 (1.700 bề mặt fBm) trong {time.time() - t0:.1f}s.")

fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.3))
for ax, (key, ylabel, col) in zip(axes, cfg_orn):
    mu = np.array(fbm_summary[key]["mean"])
    sd = np.array(fbm_summary[key]["std"])
    ax.plot(H_GRID, mu, color=col, lw=2)
    ax.fill_between(H_GRID, mu - sd, mu + sd, color=col, alpha=0.2)
    ax.axhline(RAND_REF[key], color="black", linestyle="--", label="random network")
    ax.set_xlabel("Hurst exponent, $h$")
    ax.set_ylabel(ylabel)
    ax.legend(frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

plt.suptitle("[REPLICATION] Hình 3(c)–(e): Quan hệ đơn điệu giữa các chỉ số mạng và độ nhám Hurst $h$", y=1.02)
plt.tight_layout()
plt.savefig(CONFIG["paths"]["figures"] / "fig3cde_fbm.png", dpi=300, bbox_inches="tight")
plt.show()

save_manifest("stage6_fbm", {"h_grid": H_GRID.tolist(), "n_samples_per_h": n_rep_fbm})


# %% [markdown]
#  ## Giai đoạn 7: Mô hình Ising 2D và Chuyển pha tại $T_r = 1$ (*Ising Surfaces* — Mục III.E, Hình 4)
# 
# 
# 
#  - Đúng theo Công thức (13) của bài báo: chiều cao bề mặt tại vị trí $i$ là **tổng spin tích lũy qua 30.000 bước Monte Carlo** $S_i = \sum_{t=1}^{30000} \sigma_i(t)$ trên lưới $250 \times 250$, với nhiệt độ tới hạn $T_c = \frac{2}{\ln(1+\sqrt{2})} \approx 2.269185$.
# 
#  - Dùng chung hàm mô phỏng tích lũy `simulate_ising_accumulated_batch` cho cả Hình 4a, Hình 4b và đường cong chuyển pha Hình 4c–e ($10$ bề mặt cho mỗi $T_r \in \{0.5, 0.6, \dots, 2.5\}$).

# %%
# ==============================================================================
# CELL 7: MÔ HÌNH ISING 2D VÀ CHUYỂN PHA TẠI Tr = 1 (GIAI ĐOẠN 7 - TÁI TẠO HÌNH 4)
# ==============================================================================

TC_ISING = 2.0 / np.log(1.0 + np.sqrt(2.0))


def simulate_ising_accumulated_batch(n_samples=10, size=250, T_r=1.0, n_steps=30000, n_eq=2000, seed=42):
    """
    Mô phỏng đồng thời n_samples bề mặt tích lũy Ising S_i = sum_t sigma_i(t) (Eq. 13)
    bằng thuật toán Metropolis bàn cờ vector hóa trên GPU (tự động fallback về CPU nếu không có CUDA).
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    T = float(T_r) * TC_ISING
    beta = 1.0 / T
    exp_neg4 = float(np.exp(-4.0 * beta))
    exp_neg8 = float(np.exp(-8.0 * beta))

    # Khởi tạo đồng nhất ở pha sắt từ (Tr < 1) để tránh kẹt vách miền nhân tạo
    if T_r < 1.0:
        lat = torch.ones((n_samples, size, size), dtype=torch.float32, device=device)
    else:
        lat = torch.where(torch.rand((n_samples, size, size), device=device) < 0.5, 1.0, -1.0)

    idx = torch.arange(size, device=device)
    grid_even = ((idx[:, None] + idx[None, :]) % 2 == 0).unsqueeze(0)
    masks = (grid_even, ~grid_even)
    surface = torch.zeros((n_samples, size, size), dtype=torch.float32, device=device)

    with torch.no_grad():
        for step in tqdm(range(n_eq + n_steps), desc=f"MC steps (Tr={T_r})", leave=False):
            for mask in masks:
                nb = (
                    torch.roll(lat, 1, dims=1)
                    + torch.roll(lat, -1, dims=1)
                    + torch.roll(lat, 1, dims=2)
                    + torch.roll(lat, -1, dims=2)
                )
                dE = 2.0 * lat * nb
                prob = torch.where(dE <= 0, 1.0, torch.where(dE == 4, exp_neg4, exp_neg8))
                flip = mask & (torch.rand_like(lat) < prob)
                lat = torch.where(flip, -lat, lat)
            if step >= n_eq:
                surface += lat

    # Chuẩn hóa về [0, 1] để hiển thị và giữ nguyên thứ tự tương đối của các pixel
    s_min = surface.amin(dim=(1, 2), keepdim=True)
    s_max = surface.amax(dim=(1, 2), keepdim=True)
    diff = s_max - s_min
    out = torch.where(diff > 0, (surface - s_min) / diff, torch.zeros_like(surface))
    return out.cpu().numpy()


# 1. Minh họa Hình 4(a) & 4(b) dùng đúng bề mặt tích lũy S_i = sum_t sigma_i(t)
Tr_demo = [0.8, 0.9, 1.0, 1.1, 1.2]
fig, axes = plt.subplots(2, 5, figsize=(18, 7.2))
for col, tr in enumerate(Tr_demo):
    surf = simulate_ising_accumulated_batch(
        n_samples=1,
        size=CONFIG["ising"]["size"],
        T_r=tr,
        n_steps=CONFIG["ising"]["n_steps"],
        n_eq=CONFIG["ising"]["n_eq"],
        seed=100 + col,
    )[0]
    axes[0, col].imshow(surf, cmap="RdBu_r", vmin=0, vmax=1)
    axes[0, col].set_title(f"$T_r = {tr:.1f}$", fontsize=12)
    axes[0, col].axis("off")

    W_tr = fast_ordinal_matrix(surf, dx=2, dy=2)
    draw_ordinal_network_paper_style(axes[1, col], W_tr, seed=30 + col)

axes[0, 0].set_ylabel("(a) Bề mặt tích lũy $S_i$", fontsize=11)
plt.suptitle("[REPLICATION] Hình 4(a)–(b): Bề mặt tích lũy Ising 2D và mạng thứ tự quanh điểm tới hạn $T_r = 1$", y=0.98)
plt.tight_layout()
plt.savefig(CONFIG["paths"]["figures"] / "fig4ab_ising.png", dpi=300, bbox_inches="tight")
plt.show()

# 2. Quét 21 mức nhiệt độ rút gọn Tr in {0.5, 0.6, ..., 2.5}, 10 bề mặt mỗi mức
TR_GRID = np.round(np.arange(0.5, 2.51, 0.1), 1)
n_rep_ising = CONFIG["ising"]["n_samples"]
ising_summary = {k: {"mean": [], "std": []} for k in ["gini", "H_gn", "avg_shortest_path"]}

t0 = time.time()
for idx, tr in enumerate(TR_GRID):
    surfs = simulate_ising_accumulated_batch(
        n_samples=n_rep_ising,
        size=CONFIG["ising"]["size"],
        T_r=float(tr),
        n_steps=CONFIG["ising"]["n_steps"],
        n_eq=CONFIG["ising"]["n_eq"],
        seed=1000 + idx,
    )
    m_list = [compute_metrics_from_matrix(fast_ordinal_matrix(s, 2, 2)) for s in surfs]
    for k in ising_summary:
        arr = np.array([m[k] for m in m_list])
        ising_summary[k]["mean"].append(float(arr.mean()))
        ising_summary[k]["std"].append(float(arr.std()))

print(f"Hoàn thành Giai đoạn 7 (Ising 21 mức Tr) trong {time.time() - t0:.1f}s.")

fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.3))
for ax, (key, ylabel, col) in zip(axes, cfg_orn):
    mu = np.array(ising_summary[key]["mean"])
    sd = np.array(ising_summary[key]["std"])
    ax.plot(TR_GRID, mu, color=col, lw=2)
    ax.fill_between(TR_GRID, mu - sd, mu + sd, color=col, alpha=0.2)
    ax.axvline(1.0, color="#e53e3e", linestyle=":", lw=1.3, label="$T_r = 1.0$")
    ax.axhline(RAND_REF[key], color="black", linestyle="--", label="random ordinal network")
    ax.set_xlabel("Temperature, $T_r$")
    ax.set_ylabel(ylabel)
    ax.legend(frameon=False, fontsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

plt.suptitle("[REPLICATION] Hình 4(c)–(e): Cực trị của các chỉ số mạng tại điểm chuyển pha $T_r = 1$", y=1.02)
plt.tight_layout()
plt.savefig(CONFIG["paths"]["figures"] / "fig4cde_ising.png", dpi=300, bbox_inches="tight")
plt.show()

save_manifest("stage7_ising", {"tr_grid": TR_GRID.tolist(), "n_samples_per_tr": n_rep_ising})


# %% [markdown]
#  ## Giai đoạn 8: Cơ sở dữ liệu kết cấu *Normalized Brodatz* (112 ảnh — Mục III.F, Hình 5)
# 
# 
# 
#  - Nạp và kiểm kê đủ **112 ảnh kết cấu chuẩn hóa** ($640 \times 640$, 8-bit grayscale) kèm checksum SHA-256 vào manifest.
# 
#  - **Hình 5(a)–(b):** Biểu diễn toàn bộ 112 ảnh trên mặt phẳng $(H_{\mathrm{GN}}, \langle l \rangle)$ và đánh dấu đúng 6 kết cấu tiêu biểu `D71, D78, D18, D49, D81, D86`.
# 
#  - **Hình 5(c)–(d):** Xây dựng riêng **mạng thứ tự ngang** (`direction="horizontal"`) và **mạng thứ tự dọc** (`direction="vertical"`) với $d_x=d_y=2$, tính độ lệch bất đẳng hướng $H_{\mathrm{GN}}^{\mathrm{Horizontal}} - H_{\mathrm{GN}}^{\mathrm{Vertical}}$ và đánh dấu 6 kết cấu cực trị `D15, D21, D68, D38, D55, D56`.

# %%
# ==============================================================================
# CELL 8: PHÂN TÍCH 112 ẢNH KẾT CẤU NORMALIZED BRODATZ (GIAI ĐOẠN 8 - HÌNH 5)
# ==============================================================================

BRODATZ_DIR = (CONFIG["paths"]["data"] / "brodatz").resolve()
BRODATZ_DIR.mkdir(parents=True, exist_ok=True)

_ssl_ctx = ssl.create_default_context()
_ssl_ctx.check_hostname = False
_ssl_ctx.verify_mode = ssl.CERT_NONE


def _fetch_bytes(url, timeout=30):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout, context=_ssl_ctx) as resp:
        return resp.read()


def _find_local_brodatz(folder: Path, idx: int):
    for ext in (".png", ".gif", ".tif", ".tiff", ".jpg"):
        p = folder / f"D{idx}{ext}"
        if p.exists():
            return p
    return None


missing_idx = {i for i in range(1, 113) if _find_local_brodatz(BRODATZ_DIR, i) is None}
if missing_idx:
    try:
        zip_bytes = _fetch_bytes("https://multibandtexture.recherche.usherbrooke.ca/original_brodatz.zip", timeout=60)
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            for member in zf.namelist():
                stem, ext = os.path.splitext(os.path.basename(member))
                if stem.upper().startswith("D") and stem[1:].isdigit():
                    idx = int(stem[1:])
                    if idx in missing_idx and ext.lower() in {".gif", ".png", ".tif", ".tiff", ".jpg"}:
                        Image.open(zf.open(member)).convert("L").save(BRODATZ_DIR / f"D{idx}.png")
                        missing_idx.remove(idx)
    except Exception as e:
        print(f"Chuyển sang tải dự phòng từng ảnh ({e})...")

if missing_idx:
    def _dl_one(idx):
        if _find_local_brodatz(BRODATZ_DIR, idx) is not None:
            return
        try:
            data = _fetch_bytes(f"https://www.ux.uis.no/~tranden/brodatz/D{idx}.gif", timeout=20)
            Image.open(io.BytesIO(data)).convert("L").save(BRODATZ_DIR / f"D{idx}.png")
        except Exception:
            pass
    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(_dl_one, sorted(missing_idx)))

brodatz_images = {}
manifest_brodatz = []
for idx in range(1, 113):
    fpath = _find_local_brodatz(BRODATZ_DIR, idx)
    if fpath is not None:
        arr = np.array(Image.open(fpath).convert("L"), dtype=np.float64)
        brodatz_images[f"D{idx}"] = arr
        manifest_brodatz.append({
            "name": f"D{idx}",
            "shape": list(arr.shape),
            "sha256": hashlib.sha256(fpath.read_bytes()).hexdigest()[:16],
        })

print(f"Đã kiểm kê {len(brodatz_images)}/112 ảnh Normalized Brodatz.")

# Tính toàn bộ metric (mạng đầy đủ + mạng ngang + mạng dọc)
rows_brodatz = []
for idx in range(1, 113):
    name = f"D{idx}"
    if name not in brodatz_images:
        continue
    im = brodatz_images[name]
    m_both = compute_metrics_from_matrix(fast_ordinal_matrix(im, 2, 2, direction="both"))
    m_horz = compute_metrics_from_matrix(fast_ordinal_matrix(im, 2, 2, direction="horizontal"), compute_asp=False)
    m_vert = compute_metrics_from_matrix(fast_ordinal_matrix(im, 2, 2, direction="vertical"), compute_asp=False)
    rows_brodatz.append({
        "index": idx,
        "name": name,
        "gini": m_both["gini"],
        "H_gn": m_both["H_gn"],
        "asp": m_both["avg_shortest_path"],
        "H_gn_horz": m_horz["H_gn"],
        "H_gn_vert": m_vert["H_gn"],
        "H_gn_diff": m_horz["H_gn"] - m_vert["H_gn"],
    })

df_brodatz = pd.DataFrame(rows_brodatz)
df_brodatz.to_csv(CONFIG["paths"]["tables"] / "brodatz_112_metrics.csv", index=False)

# Vẽ Hình 5(a) và 5(c) chuẩn xác theo bài báo
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Hình 5(a): <l> theo H_GN
axes[0].scatter(df_brodatz["H_gn"], df_brodatz["asp"], color="#718096", edgecolors="black", alpha=0.75, s=48, label="112 Brodatz textures")
axes[0].scatter(RAND_REF["H_gn"], RAND_REF["avg_shortest_path"], color="black", marker="X", s=110, label="Random ordinal network")
hi_5a = ["D71", "D78", "D18", "D49", "D81", "D86"]
for name in hi_5a:
    sub = df_brodatz[df_brodatz["name"] == name]
    if not sub.empty:
        r = sub.iloc[0]
        axes[0].scatter(r["H_gn"], r["asp"], color="#2b6cb0", edgecolors="black", s=85, zorder=6)
        axes[0].annotate(name, (r["H_gn"], r["asp"]), xytext=(5, 4), textcoords="offset points", fontweight="bold", color="#2b6cb0")
axes[0].set_xlabel(r"Global node entropy, $H_{\mathrm{GN}}$")
axes[0].set_ylabel(r"Average weighted shortest path, $\langle l \rangle$")
axes[0].set_title("Hình 5(a): Không gian đặc trưng $(H_{\\mathrm{GN}}, \\langle l \\rangle)$")
axes[0].legend(frameon=False)
axes[0].spines["top"].set_visible(False)
axes[0].spines["right"].set_visible(False)

# Hình 5(c): Chênh lệch H_GN^Horizontal - H_GN^Vertical
axes[1].scatter(df_brodatz["index"], df_brodatz["H_gn_diff"], color="#718096", edgecolors="black", alpha=0.75, s=48)
axes[1].axhline(0.0, color="black", linestyle="--", lw=1.2)
hi_5c = ["D15", "D21", "D68", "D38", "D55", "D56"]
for name in hi_5c:
    sub = df_brodatz[df_brodatz["name"] == name]
    if not sub.empty:
        r = sub.iloc[0]
        axes[1].scatter(r["index"], r["H_gn_diff"], color="#c53030", edgecolors="black", s=85, zorder=6)
        axes[1].annotate(name, (r["index"], r["H_gn_diff"]), xytext=(5, 3), textcoords="offset points", fontweight="bold", color="#c53030")
axes[1].set_xlabel("Chỉ số ảnh Brodatz (D1 – D112)")
axes[1].set_ylabel(r"$H_{\mathrm{GN}}^{\mathrm{Horizontal}} - H_{\mathrm{GN}}^{\mathrm{Vertical}}$")
axes[1].set_title("Hình 5(c): Phát hiện tính bất đẳng hướng ngang / dọc")
axes[1].spines["top"].set_visible(False)
axes[1].spines["right"].set_visible(False)

plt.suptitle("[REPLICATION] Hình 5: Phân tích 112 kết cấu Normalized Brodatz", y=1.02)
plt.tight_layout()
plt.savefig(CONFIG["paths"]["figures"] / "fig5ac_brodatz.png", dpi=300, bbox_inches="tight")
plt.show()

# Hình 5(b) & 5(d): Gallery 12 ảnh tiêu biểu
fig, axes = plt.subplots(2, 6, figsize=(16, 5.5))
for col, name in enumerate(hi_5a):
    if name in brodatz_images:
        axes[0, col].imshow(brodatz_images[name], cmap="gray", vmin=0, vmax=255)
    axes[0, col].set_title(f"{name} (5b)", fontsize=10)
    axes[0, col].axis("off")

for col, name in enumerate(hi_5c):
    if name in brodatz_images:
        axes[1, col].imshow(brodatz_images[name], cmap="gray", vmin=0, vmax=255)
    axes[1, col].set_title(f"{name} (5d)", fontsize=10)
    axes[1, col].axis("off")

plt.suptitle("[REPLICATION] Hình 5(b) & 5(d): Các kết cấu tiêu biểu được đánh dấu", y=1.01)
plt.tight_layout()
plt.savefig(CONFIG["paths"]["figures"] / "fig5bd_gallery.png", dpi=300, bbox_inches="tight")
plt.show()

save_manifest("stage8_brodatz", {"count": len(brodatz_images), "files": manifest_brodatz[:5]})


# %% [markdown]
#  ## Giai đoạn 9: So sánh với GLCM, Phân loại & Độ bền vững trước nhiễu (Mục III.G, Hình 6)
# 
# 
#  - **Bài toán A (Hình 6a–c):** Phân loại 17 lớp chỉ số Hurst $h \in \{0.10, \dots, 0.90\}$ trên 1.700 bề mặt fBm bằng KNN (10-fold CV).
# 
#  - **Bài toán B (Hình 6d–e):** Phân loại nhị phân pha Ising $T_r = 0.99$ (1.000 mẫu) vs $T_r = 1.01$ (1.000 mẫu) bằng Logistic Regression (10-fold CV).

# %%
# ==============================================================================
# CELL 9: SO SÁNH ORDINAL NETWORK VS GLCM & ĐỘ BỀN NHIỄU (GIAI ĐOẠN 9 - HÌNH 6)
# ==============================================================================


ORDINAL_FEAT_NAMES = [
    "Global node entropy",
    "Avg. weighted shortest path",
    "Gini index of edge weights",
    "Strength variance",
    "Strength kurtosis",
    "Weighted transitivity",
]
GLCM_FEAT_NAMES = ["Contrast", "Dissimilarity", "Homogeneity", "Energy", "Correlation"]
GLCM_DISTANCES = [1, 2, 3, 4, 5]
GLCM_ANGLES = [0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]


class GLCMConfigSelector(BaseEstimator, TransformerMixin):
    """Chọn cột (D, theta) tốt nhất bên trong tập train của từng fold để chống leakage."""
    def __init__(self, col_idx=0):
        self.col_idx = col_idx

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X[:, [self.col_idx]]


def extract_ordinal_and_glcm(img):
    """Trích xuất 6 đặc trưng Ordinal Network, vector 576 trọng số cạnh và 5x5x4 GLCM."""
    W = fast_ordinal_matrix(img, dx=2, dy=2, direction="both")
    m = compute_metrics_from_matrix(W, compute_asp=True, compute_extended=True)
    ord_6 = np.array([
        m["H_gn"],
        m["avg_shortest_path"],
        m["gini"],
        m["strength_variance"],
        m["strength_kurtosis"],
        m["weighted_transitivity"],
    ], dtype=np.float64)

    arr = np.asarray(img, dtype=np.float64)
    s_min, s_max = arr.min(), arr.max()
    img_u8 = (
        np.rint(255.0 * (arr - s_min) / (s_max - s_min)).astype(np.uint8)
        if s_max > s_min
        else np.zeros_like(arr, dtype=np.uint8)
    )
    glcm = graycomatrix(
        img_u8, distances=GLCM_DISTANCES, angles=GLCM_ANGLES,
        levels=256, symmetric=True, normed=True,
    )
    glcm_grid = np.stack([graycoprops(glcm, p.lower()) for p in GLCM_FEAT_NAMES], axis=0)  # (5, 5, 4)
    return ord_6, W.ravel(), glcm_grid


def add_salt_and_pepper(img, noise_frac, rng):
    """Thay thế ngẫu nhiên tỉ lệ noise_frac pixel bằng min hoặc max của ảnh."""
    if noise_frac <= 0.0:
        return img.copy()
    out = img.copy()
    v_min, v_max = float(out.min()), float(out.max())
    mask = rng.random(out.shape) < noise_frac
    salt = rng.random(out.shape) < 0.5
    out[mask & salt] = v_max
    out[mask & (~salt)] = v_min
    return out


# ------------------------------------------------------------------------------
# BÀI TOÁN A (Hình 6a, 6b, 6c): Dự đoán Hurst exponent h của bề mặt fBm
# ------------------------------------------------------------------------------
fbm_all_imgs, y_fbm = [], []
for cls_idx, h_val in enumerate(H_GRID):
    for im in fbm_surfaces_by_h[float(h_val)]:
        fbm_all_imgs.append(im)
        y_fbm.append(cls_idx)
y_fbm = np.array(y_fbm)

# Đã đổi Parallel(n_jobs=-1) -> vòng lặp trực tiếp để tránh lỗi BrokenProcessPool
res_fbm = [extract_ordinal_and_glcm(im) for im in tqdm(fbm_all_imgs, desc="Trích xuất fBm (clean)")]
X_ord_fbm = np.array([r[0] for r in res_fbm])
W_ord_fbm = np.array([r[1] for r in res_fbm])
X_glcm_fbm = np.array([r[2] for r in res_fbm])  # (1700, 5, 5, 4)

cv_outer = StratifiedKFold(n_splits=CONFIG["classification"]["cv_folds"], shuffle=True, random_state=CONFIG["seed"])
cv_inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=CONFIG["seed"])
k_grid = CONFIG["classification"]["k_grid"]

# Đánh giá không leakage (Nested CV cho tham số k và (D, theta)) - n_jobs=1
ord_fbm_scores = {}
for j, name in enumerate(tqdm(ORDINAL_FEAT_NAMES, desc="CV Ordinal (fBm)")):
    pipe = Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier())])
    gs = GridSearchCV(pipe, {"knn__n_neighbors": k_grid}, cv=cv_inner, n_jobs=1)
    sc = cross_val_score(gs, X_ord_fbm[:, [j]], y_fbm, cv=cv_outer, n_jobs=1)
    ord_fbm_scores[name] = (float(sc.mean()), float(sc.std()))

glcm_fbm_scores = {}
for p_idx, name in enumerate(tqdm(GLCM_FEAT_NAMES, desc="CV GLCM (fBm)")):
    X_flat_dt = X_glcm_fbm[:, p_idx].reshape(len(y_fbm), -1)  # 20 cấu hình (D, theta)
    pipe = Pipeline([
        ("sel", GLCMConfigSelector()),
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier()),
    ])
    gs = GridSearchCV(
        pipe,
        {"sel__col_idx": list(range(20)), "knn__n_neighbors": k_grid},
        cv=cv_inner,
        n_jobs=1,
    )
    sc = cross_val_score(gs, X_flat_dt, y_fbm, cv=cv_outer, n_jobs=1)
    glcm_fbm_scores[name] = (float(sc.mean()), float(sc.std()))

# Vẽ Hình 6(a) và Hình 6(b)
fig, axes = plt.subplots(1, 3, figsize=(17.5, 4.8))

labels_6 = ORDINAL_FEAT_NAMES + GLCM_FEAT_NAMES
means_6a = [ord_fbm_scores[n][0] for n in ORDINAL_FEAT_NAMES] + [glcm_fbm_scores[n][0] for n in GLCM_FEAT_NAMES]
stds_6a = [ord_fbm_scores[n][1] for n in ORDINAL_FEAT_NAMES] + [glcm_fbm_scores[n][1] for n in GLCM_FEAT_NAMES]
cols_6 = ["#2b6cb0"] * 6 + ["#c53030"] * 5
y_pos = np.arange(len(labels_6))[::-1]

axes[0].barh(y_pos, means_6a, xerr=stds_6a, color=cols_6, alpha=0.88, capsize=3)
axes[0].axvline(1.0 / len(H_GRID), color="black", linestyle="--", lw=1.2, label="Baseline (1/17)")
axes[0].set_yticks(y_pos)
axes[0].set_yticklabels(labels_6, fontsize=9)
axes[0].set_xlabel("Accuracy (Nested 10-fold CV)")
axes[0].set_title("Hình 6(a): Phân loại Hurst $h$ (fBm)")
axes[0].legend(frameon=False)
axes[0].spines["top"].set_visible(False)
axes[0].spines["right"].set_visible(False)

# Ma trận nhầm lẫn Hình 6(b)
gs_hgn = GridSearchCV(
    Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier())]),
    {"knn__n_neighbors": k_grid}, cv=cv_inner, n_jobs=1
)
y_pred_hgn = cross_val_predict(gs_hgn, X_ord_fbm[:, [0]], y_fbm, cv=cv_outer, n_jobs=1)
axes[1].imshow(confusion_matrix(y_fbm, y_pred_hgn, normalize="true"), origin="lower", cmap="Blues", vmin=0, vmax=1)
axes[1].set_title("Hình 6(b1): Global node entropy")
axes[1].set_xlabel("Predicted $h$")
axes[1].set_ylabel("True $h$")

gs_hom = GridSearchCV(
    Pipeline([("sel", GLCMConfigSelector()), ("scaler", StandardScaler()), ("knn", KNeighborsClassifier())]),
    {"sel__col_idx": list(range(20)), "knn__n_neighbors": k_grid}, cv=cv_inner, n_jobs=1
)
y_pred_hom = cross_val_predict(gs_hom, X_glcm_fbm[:, 2].reshape(len(y_fbm), -1), y_fbm, cv=cv_outer, n_jobs=1)
axes[2].imshow(confusion_matrix(y_fbm, y_pred_hom, normalize="true"), origin="lower", cmap="Reds", vmin=0, vmax=1)
axes[2].set_title("Hình 6(b2): GLCM Homogeneity")
axes[2].set_xlabel("Predicted $h$")
axes[2].set_ylabel("True $h$")

plt.suptitle("[REPLICATION] Hình 6(a)–(b): So sánh Ordinal Network và GLCM trên bề mặt fBm", y=1.02)
plt.tight_layout()
plt.savefig(CONFIG["paths"]["figures"] / "fig6ab_fbm_cls.png", dpi=300, bbox_inches="tight")
plt.show()

# Hình 6(c): Độ bền vững nhiễu muối tiêu trên fBm (PCA fit chặt chẽ trong từng fold train)
noise_fracs = np.linspace(0.0, 0.5, 11)
curves_6c = {k: {"mean": [], "std": []} for k in [
    "Global node entropy", "GLCM Homogeneity", "PCA of edge weights (5 PCs)", "All 5 GLCM features"
]}

for nf in tqdm(noise_fracs, desc="Nhiễu S&P (fBm)"):
    rng_n = np.random.default_rng(int(round(nf * 1000)) + 77)
    noisy_imgs = [add_salt_and_pepper(im, nf, rng_n) for im in fbm_all_imgs]
    res_n = [extract_ordinal_and_glcm(im) for im in noisy_imgs]
    Xo = np.array([r[0] for r in res_n])
    Wo = np.array([r[1] for r in res_n])
    Xg = np.array([r[2] for r in res_n])

    pipelines_6c = {
        "Global node entropy": (make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7)), Xo[:, [0]]),
        "GLCM Homogeneity": (make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7)), Xg[:, 2, 0, [0]]),
        "PCA of edge weights (5 PCs)": (make_pipeline(StandardScaler(), PCA(n_components=5, random_state=42), KNeighborsClassifier(n_neighbors=7)), Wo),
        "All 5 GLCM features": (make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7)), Xg[:, :, 0, 0]),
    }
    for label, (clf, X_sub) in pipelines_6c.items():
        sc = cross_val_score(clf, X_sub, y_fbm, cv=cv_outer, n_jobs=1)
        curves_6c[label]["mean"].append(float(sc.mean()))
        curves_6c[label]["std"].append(float(sc.std()))

# ==============================================================================
#ISING (HÌNH 6d - 6e) — FULL CHECKPOINT & RESUME
# ==============================================================================


# --- Tùy chọn ---
TEST_FAST = False  # False = 1000 ảnh/lớp, 11 mức nhiễu | True = 100 ảnh/lớp, 6 mức nhiễu

if "CONFIG" in globals():
    out_dir = Path(CONFIG["paths"]["figures"])
    cv_folds = CONFIG["classification"]["cv_folds"]
    seed_cfg = CONFIG["seed"]
    n_is_default = CONFIG["classification"]["ising_per_cls"]
else:
    out_dir = Path("./outputs/figures")
    cv_folds = 10
    seed_cfg = 42
    n_is_default = 1000

out_dir.mkdir(parents=True, exist_ok=True)
TC_ISING = 2.0 / np.log(1.0 + np.sqrt(2.0))

def fast_ordinal_matrix(image, dx=2, dy=2, direction="both"):
    """
    Phiên bản vector hóa tốc độ cao dùng mã hóa Lehmer (hệ cơ số giai thừa).
    Trả về ma trận kề có trọng số W kích thước (n_nodes, n_nodes) theo thứ tự từ điển chuẩn.
    """
    img = np.asarray(image, dtype=np.float64)
    Nx, Ny = img.shape
    nx_sym = Nx - dx + 1
    ny_sym = Ny - dy + 1
    n_elem = dx * dy

    windows = sliding_window_view(img, (dx, dy))
    flat = windows.reshape(-1, n_elem)

    # Tính thứ hạng (rank) của từng phần tử trong cửa sổ (stable)
    order = np.argsort(flat, axis=-1, kind="mergesort")
    ranks = np.empty_like(order)
    np.put_along_axis(ranks, order, np.arange(n_elem), axis=-1)

    # Chuyển hoán vị sang chỉ số nguyên duy nhất [0 .. n_elem! - 1]
    symbols = np.zeros(len(flat), dtype=np.int64)
    fact = math.factorial(n_elem - 1)
    n_nodes = fact * n_elem
    for i in range(n_elem - 1):
        smaller_right = np.sum(ranks[:, i + 1 :] < ranks[:, i : i + 1], axis=-1)
        symbols += smaller_right * fact
        fact //= (n_elem - 1 - i)

    symbols = symbols.reshape(nx_sym, ny_sym)
    u_list, v_list = [], []
    if direction in ("both", "horizontal"):
        u_list.append(symbols[:, :-1].ravel())
        v_list.append(symbols[:, 1:].ravel())
    if direction in ("both", "vertical"):
        u_list.append(symbols[:-1, :].ravel())
        v_list.append(symbols[1:, :].ravel())

    u = np.concatenate(u_list)
    v = np.concatenate(v_list)
    counts_1d = np.bincount(u * n_nodes + v, minlength=n_nodes * n_nodes)
    W = counts_1d.reshape(n_nodes, n_nodes).astype(np.float64)
    total = W.sum()
    if total > 0:
        W /= total
    return W


def compute_metrics_from_matrix(W, compute_asp=True, compute_extended=False):
    """
    Tính các chỉ số mạng từ ma trận kề có trọng số W:
    - gini, H_gn, avg_shortest_path
    - (Tùy chọn) strength_variance, strength_kurtosis, weighted_transitivity
    """
    w_nz = W[W > 0]
    if len(w_nz) == 0:
        res = {"gini": 0.0, "H_gn": 0.0, "avg_shortest_path": 0.0}
        if compute_extended:
            res.update({"strength_variance": 0.0, "strength_kurtosis": 0.0, "weighted_transitivity": 0.0})
        return res

    # 1. Gini index (Eq. 11)
    w_sorted = np.sort(w_nz)
    n_e = len(w_sorted)
    gini = float(np.sum((2 * np.arange(1, n_e + 1) - n_e - 1) * w_sorted) / (n_e * np.sum(w_sorted)))

    # 2. Global Node Entropy H_GN (Eqs. 7 & 8)
    in_strength = W.sum(axis=0)
    in_sum = in_strength.sum()
    p_in = in_strength / in_sum if in_sum > 0 else in_strength

    out_strength = W.sum(axis=1)
    active_out = out_strength > 0
    P_cond = W[active_out] / out_strength[active_out, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        node_ent = -np.nansum(np.where(P_cond > 0, P_cond * np.log2(P_cond), 0.0), axis=1)
    H_gn = float(np.sum(p_in[active_out] * node_ent))

    # 3. Average weighted shortest path <l>
    asp = 0.0
    if compute_asp:
        present = (in_strength + out_strength) > 0
        n_act = int(present.sum())
        if n_act > 1:
            W_sub = csr_matrix(W[np.ix_(present, present)])
            dist = shortest_path(W_sub, method="D", directed=True, unweighted=False)
            np.fill_diagonal(dist, np.inf)
            finite = np.isfinite(dist)
            asp = float(dist[finite].sum() / (n_act * (n_act - 1))) if np.any(finite) else 0.0

    res = {"gini": gini, "H_gn": H_gn, "avg_shortest_path": asp}

    if compute_extended:
        s_var = float(np.var(in_strength))
        s_kurt = float(kurtosis(in_strength, fisher=True, bias=False)) if np.std(in_strength) > 0 else 0.0
        W_undir = W + W.T
        np.fill_diagonal(W_undir, 0.0)
        G_u = nx.from_numpy_array(W_undir)
        w_trans = float(nx.average_clustering(G_u, weight="weight"))
        res.update({
            "strength_variance": s_var,
            "strength_kurtosis": s_kurt,
            "weighted_transitivity": w_trans,
        })

    return res


def simulate_ising_accumulated_batch(n_samples=10, size=250, T_r=1.0, n_steps=30000, n_eq=2000, seed=42):
    """
    Mô phỏng đồng thời n_samples bề mặt tích lũy Ising S_i = sum_t sigma_i(t) (Eq. 13)
    bằng thuật toán Metropolis bàn cờ vector hóa trên GPU (fallback CPU nếu không có CUDA).
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    T = float(T_r) * TC_ISING
    beta = 1.0 / T
    exp_neg4 = float(np.exp(-4.0 * beta))
    exp_neg8 = float(np.exp(-8.0 * beta))

    # Khởi tạo ngẫu nhiên đồng nhất (±1) cho CẢ Tr < 1 và Tr > 1
    lat = torch.where(torch.rand((n_samples, size, size), device=device) < 0.5, 1.0, -1.0)

    idx = torch.arange(size, device=device)
    grid_even = ((idx[:, None] + idx[None, :]) % 2 == 0).unsqueeze(0)
    masks = (grid_even, ~grid_even)
    surface = torch.zeros((n_samples, size, size), dtype=torch.float32, device=device)

    with torch.no_grad():
        pbar = tqdm(
            range(n_eq + n_steps),
            desc=f"MC Tr={T_r} (batch {n_samples})",
            leave=False,
            mininterval=0.5,
        )
        for step in pbar:
            for mask in masks:
                nb = (
                    torch.roll(lat, 1, dims=1)
                    + torch.roll(lat, -1, dims=1)
                    + torch.roll(lat, 1, dims=2)
                    + torch.roll(lat, -1, dims=2)
                )
                dE = 2.0 * lat * nb
                prob = torch.where(dE <= 0, 1.0, torch.where(dE == 4, exp_neg4, exp_neg8))
                flip = mask & (torch.rand_like(lat) < prob)
                lat = torch.where(flip, -lat, lat)
            if step >= n_eq:
                surface += lat

    s_min = surface.amin(dim=(1, 2), keepdim=True)
    s_max = surface.amax(dim=(1, 2), keepdim=True)
    diff = s_max - s_min
    out = torch.where(diff > 0, (surface - s_min) / diff, torch.zeros_like(surface))
    return out.cpu().numpy()


# ==============================================================================
# 2. KHAI BÁO ĐẶC TRƯNG & HÀM PHỤ TRỢ (CELL 9)
# ==============================================================================
ORDINAL_FEAT_NAMES = [
    "Global node entropy",
    "Avg. weighted shortest path",
    "Gini index of edge weights",
    "Strength variance",
    "Strength kurtosis",
    "Weighted transitivity",
]
GLCM_FEAT_NAMES = ["Contrast", "Dissimilarity", "Homogeneity", "Energy", "Correlation"]
GLCM_DISTANCES = [1, 2, 3, 4, 5]
GLCM_ANGLES = [0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]


class GLCMConfigSelector(BaseEstimator, TransformerMixin):
    def __init__(self, col_idx=0):
        self.col_idx = col_idx

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X[:, [self.col_idx]]


def extract_ordinal_and_glcm(img):
    W = fast_ordinal_matrix(img, dx=2, dy=2, direction="both")
    m = compute_metrics_from_matrix(W, compute_asp=True, compute_extended=True)
    ord_6 = np.array([
        m["H_gn"],
        m["avg_shortest_path"],
        m["gini"],
        m["strength_variance"],
        m["strength_kurtosis"],
        m["weighted_transitivity"],
    ], dtype=np.float64)

    arr = np.asarray(img, dtype=np.float64)
    s_min, s_max = arr.min(), arr.max()
    img_u8 = (
        np.rint(255.0 * (arr - s_min) / (s_max - s_min)).astype(np.uint8)
        if s_max > s_min
        else np.zeros_like(arr, dtype=np.uint8)
    )
    glcm = graycomatrix(
        img_u8, distances=GLCM_DISTANCES, angles=GLCM_ANGLES,
        levels=256, symmetric=True, normed=True,
    )
    glcm_grid = np.stack([graycoprops(glcm, p.lower()) for p in GLCM_FEAT_NAMES], axis=0)
    return ord_6, W.ravel(), glcm_grid


def add_salt_and_pepper(img, noise_frac, rng):
    if noise_frac <= 0.0:
        return img.copy()
    out = img.copy()
    v_min, v_max = float(out.min()), float(out.max())
    mask = rng.random(out.shape) < noise_frac
    salt = rng.random(out.shape) < 0.5
    out[mask & salt] = v_max
    out[mask & (~salt)] = v_min
    return out


# ==============================================================================
# 3. CHẠY THÍ NGHIỆM ISING + TỰ ĐỘNG CHECKPOINT & RESUME
# ==============================================================================
print(
    f"Thiết bị chạy Ising: {'GPU - ' + torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}",
    flush=True,
)

n_is_cls = 100 if TEST_FAST else n_is_default
batch_size = 10
noise_fracs = np.linspace(0.0, 0.5, 6 if TEST_FAST else 11)
tag = "fast" if TEST_FAST else "full"

ckpt_dir = out_dir / f"ising_ckpt_{tag}"
batch_dir = ckpt_dir / "batches"
batch_dir.mkdir(parents=True, exist_ok=True)
clean_cache_path = ckpt_dir / f"ising_cls_cache_{tag}.npz"

# 3.1. Sinh ảnh Ising theo batch 10 ảnh + lưu checkpoint ngay sau mỗi batch
ising_imgs_cls = []
for tr_val, seed_b in [(0.99, 5000), (1.01, 9000)]:
    outer_pbar = tqdm(
        range(0, n_is_cls, batch_size),
        desc=f"Sinh Ising Tr={tr_val}",
        unit="batch",
    )
    skipped, generated = 0, 0
    for b in outer_pbar:
        cur_n = min(batch_size, n_is_cls - b)
        b_file = batch_dir / f"Tr{tr_val:.2f}_b{b:04d}.npy"

        if b_file.exists():
            batch_imgs = np.load(b_file)
            if batch_imgs.shape[0] == cur_n:
                skipped += 1
                ising_imgs_cls.extend(list(batch_imgs))
                outer_pbar.set_postfix(skip=skipped, new=generated)
                continue

        batch_imgs = simulate_ising_accumulated_batch(
            n_samples=cur_n,
            size=250,
            T_r=tr_val,
            n_steps=30000,
            n_eq=2000,
            seed=seed_b + b,
        ).astype(np.float32)

        tmp_file = b_file.with_suffix(".tmp.npy")
        np.save(tmp_file, batch_imgs)
        tmp_file.replace(b_file)

        generated += 1
        ising_imgs_cls.extend(list(batch_imgs))
        outer_pbar.set_postfix(skip=skipped, new=generated)

y_ising_bin = np.array([0] * n_is_cls + [1] * n_is_cls)

# 3.2. Trích xuất đặc trưng ảnh sạch + checkpoint
if clean_cache_path.exists():
    print(f"[Resume] Nạp cache ảnh sạch từ: {clean_cache_path}", flush=True)
    cached = np.load(clean_cache_path)
    X_ord_is = cached["X_ord_is"]
    W_ord_is = cached["W_ord_is"]
    X_glcm_is = cached["X_glcm_is"]
    y_ising_bin = cached["y_ising_bin"]
else:
    res_is = [
        extract_ordinal_and_glcm(im)
        for im in tqdm(ising_imgs_cls, desc="Trích xuất Ising (clean)", mininterval=0.5)
    ]
    X_ord_is = np.array([r[0] for r in res_is])
    W_ord_is = np.array([r[1] for r in res_is])
    X_glcm_is = np.array([r[2] for r in res_is])

    np.savez(
        clean_cache_path,
        X_ord_is=X_ord_is,
        W_ord_is=W_ord_is,
        X_glcm_is=X_glcm_is,
        y_ising_bin=y_ising_bin,
    )
    print(f"[Checkpoint] Đã lưu cache ảnh sạch tại: {clean_cache_path}", flush=True)

# 3.3. Đánh giá Hình 6(d)
cv_outer = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed_cfg)
cv_inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed_cfg)
logit_pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))

ord_is_scores = {
    name: (
        float((sc := cross_val_score(logit_pipe, X_ord_is[:, [j]], y_ising_bin, cv=cv_outer, n_jobs=1)).mean()),
        float(sc.std()),
    )
    for j, name in enumerate(tqdm(ORDINAL_FEAT_NAMES, desc="CV Ordinal (Ising)"))
}

glcm_is_scores = {}
for p_idx, name in enumerate(tqdm(GLCM_FEAT_NAMES, desc="CV GLCM (Ising)")):
    gs_is = GridSearchCV(
        Pipeline([("sel", GLCMConfigSelector()), ("scaler", StandardScaler()), ("lr", LogisticRegression(max_iter=1000))]),
        {"sel__col_idx": list(range(20))},
        cv=cv_inner,
        n_jobs=1,
    )
    sc = cross_val_score(
        gs_is,
        X_glcm_is[:, p_idx].reshape(len(y_ising_bin), -1),
        y_ising_bin,
        cv=cv_outer,
        n_jobs=1,
    )
    glcm_is_scores[name] = (float(sc.mean()), float(sc.std()))

# 3.4. Đánh giá độ bền nhiễu Hình 6(e) + checkpoint từng mức nhiễu
curve_keys = [
    "Gini index of edge weights",
    "GLCM Correlation",
    "PCA of edge weights (1st PC)",
    "All 5 GLCM features",
]
curves_6e = {k: {"mean": [], "std": []} for k in curve_keys}

for nf in noise_fracs:
    nf_file = ckpt_dir / f"noise_6e_nf_{nf:.2f}.json"

    if nf_file.exists():
        with open(nf_file, "r", encoding="utf-8") as f:
            nf_res = json.load(f)
        for label in curve_keys:
            curves_6e[label]["mean"].append(nf_res[label]["mean"])
            curves_6e[label]["std"].append(nf_res[label]["std"])
        print(
            f"[Resume nhiễu {nf:.2f}] Bỏ qua (đã lưu) | "
            f"PCA={nf_res['PCA of edge weights (1st PC)']['mean']:.3f} | "
            f"Gini={nf_res['Gini index of edge weights']['mean']:.3f}",
            flush=True,
        )
        continue

    t0 = time.time()
    rng_n = np.random.default_rng(int(round(nf * 1000)) + 88)
    noisy_is = [add_salt_and_pepper(im, nf, rng_n) for im in ising_imgs_cls]
    res_n = [
        extract_ordinal_and_glcm(im)
        for im in tqdm(noisy_is, desc=f"Trích xuất nhiễu {nf:.2f}", leave=False, mininterval=0.5)
    ]
    Xo = np.array([r[0] for r in res_n])
    Wo = np.array([r[1] for r in res_n])
    Xg = np.array([r[2] for r in res_n])

    pipelines_6e = {
        "Gini index of edge weights": (logit_pipe, Xo[:, [2]]),
        "GLCM Correlation": (logit_pipe, Xg[:, 4, 0, [0]]),
        "PCA of edge weights (1st PC)": (
            make_pipeline(StandardScaler(), PCA(n_components=1, random_state=42), LogisticRegression(max_iter=1000)),
            Wo,
        ),
        "All 5 GLCM features": (logit_pipe, Xg[:, :, 0, 0]),
    }

    nf_res = {}
    for label, (clf, X_sub) in pipelines_6e.items():
        sc = cross_val_score(clf, X_sub, y_ising_bin, cv=cv_outer, n_jobs=1)
        m_val, s_val = float(sc.mean()), float(sc.std())
        curves_6e[label]["mean"].append(m_val)
        curves_6e[label]["std"].append(s_val)
        nf_res[label] = {"mean": m_val, "std": s_val}

    tmp_json = nf_file.with_suffix(".tmp.json")
    with open(tmp_json, "w", encoding="utf-8") as f:
        json.dump(nf_res, f, indent=2)
    tmp_json.replace(nf_file)

    print(
        f"[Xong & Lưu nhiễu {nf:.2f}] {time.time() - t0:.1f}s | "
        f"PCA={nf_res['PCA of edge weights (1st PC)']['mean']:.3f} | "
        f"Gini={nf_res['Gini index of edge weights']['mean']:.3f}",
        flush=True,
    )

curves_path = out_dir / f"ising_curves_6e_{tag}.npz"
np.savez(
    curves_path,
    noise_fracs=noise_fracs,
    ord_means=np.array([ord_is_scores[n][0] for n in ORDINAL_FEAT_NAMES]),
    ord_stds=np.array([ord_is_scores[n][1] for n in ORDINAL_FEAT_NAMES]),
    glcm_means=np.array([glcm_is_scores[n][0] for n in GLCM_FEAT_NAMES]),
    glcm_stds=np.array([glcm_is_scores[n][1] for n in GLCM_FEAT_NAMES]),
    **{f"m_{i}": np.array(curves_6e[k]["mean"]) for i, k in enumerate(curve_keys)},
    **{f"s_{i}": np.array(curves_6e[k]["std"]) for i, k in enumerate(curve_keys)},
)

# ==============================================================================
# 4. VẼ RIÊNG HÌNH 6(d) VÀ 6(e)
# ==============================================================================
labels_6 = ORDINAL_FEAT_NAMES + GLCM_FEAT_NAMES
cols_6 = ["#2b6cb0"] * 6 + ["#c53030"] * 5
y_pos = np.arange(len(labels_6))[::-1]

fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

means_6d = [ord_is_scores[n][0] for n in ORDINAL_FEAT_NAMES] + [glcm_is_scores[n][0] for n in GLCM_FEAT_NAMES]
stds_6d = [ord_is_scores[n][1] for n in ORDINAL_FEAT_NAMES] + [glcm_is_scores[n][1] for n in GLCM_FEAT_NAMES]
axes[0].barh(y_pos, means_6d, xerr=stds_6d, color=cols_6, alpha=0.88, capsize=3)
axes[0].axvline(0.5, color="black", linestyle="--", lw=1.2, label="Baseline (50%)")
axes[0].set_yticks(y_pos)
axes[0].set_yticklabels(labels_6, fontsize=9)
axes[0].set_xlabel("Accuracy (Nested 10-fold CV)")
axes[0].set_title("Hình 6(d): Phân loại Ising ($T_r=0.99$ vs $1.01$)")
axes[0].legend(frameon=False)
axes[0].spines["top"].set_visible(False)
axes[0].spines["right"].set_visible(False)

for label, (col, mk) in [
    ("Gini index of edge weights", ("#2b6cb0", "-o")),
    ("GLCM Correlation", ("#c53030", "-^")),
    ("PCA of edge weights (1st PC)", ("#805ad5", "-d")),
    ("All 5 GLCM features", ("#4a5568", ":x")),
]:
    m, s = np.array(curves_6e[label]["mean"]), np.array(curves_6e[label]["std"])
    axes[1].plot(noise_fracs, m, mk, color=col, lw=1.8, label=label)
    axes[1].fill_between(noise_fracs, m - s, m + s, color=col, alpha=0.15)
axes[1].axhline(0.5, color="black", linestyle="--", lw=1.0)
axes[1].set_xlabel("Noise fraction")
axes[1].set_ylabel("Accuracy")
axes[1].set_title("Hình 6(e): Độ bền nhiễu (Ising)")
axes[1].legend(frameon=False, fontsize=8)
axes[1].spines["top"].set_visible(False)
axes[1].spines["right"].set_visible(False)

fig_path = out_dir / f"fig6de_ising_{tag}.png"
plt.tight_layout()
plt.savefig(fig_path, dpi=300, bbox_inches="tight")
plt.show()
print(f"Đã xuất hình tại: {fig_path}")
print(f"Đã lưu kết quả vẽ tại: {curves_path}")


