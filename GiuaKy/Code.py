# %%
!pip install networkx pandas numpy matplotlib seaborn

import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# %%
# 1. Đọc dữ liệu từ file CSV
df = pd.read_csv('Weather_VietNam_2025.csv')

# 2. Lọc các cột cần thiết
df_clean = df[['DATE', 'NAME', 'TAVG']].copy()

# 3. Chuyển cột DATE sang datetime
# Định dạng ngày/tháng/năm: DD/MM/YYYY
df_clean['DATE'] = pd.to_datetime(
    df_clean['DATE'],
    format='%d/%m/%Y',
    errors='coerce'
)

# Loại bỏ những dòng có ngày không hợp lệ
df_clean = df_clean.dropna(subset=['DATE'])

# Chuyển TAVG thành dữ liệu số
df_clean['TAVG'] = pd.to_numeric(
    df_clean['TAVG'],
    errors='coerce'
)

# Loại bỏ những dòng thiếu tên trạm
df_clean = df_clean.dropna(subset=['NAME'])

# 4. Tạo ma trận dữ liệu
weather_matrix = df_clean.pivot_table(
    index='DATE',
    columns='NAME',
    values='TAVG',
    aggfunc='mean'
)

# 5. Xử lý dữ liệu thiếu
weather_matrix = weather_matrix.interpolate(method='linear')
weather_matrix = weather_matrix.dropna()

# Kiểm tra dữ liệu trước khi tính tương quan
if weather_matrix.empty or weather_matrix.shape[1] < 2:
    raise ValueError(
        "Không đủ dữ liệu hợp lệ để xây dựng mạng lưới. "
        "Hãy kiểm tra cột DATE, NAME và TAVG."
    )

# 6. Tính ma trận tương quan Pearson
correlation_matrix = weather_matrix.corr()

# 7. Xây dựng đồ thị mạng lưới
G = nx.Graph()
stations = correlation_matrix.columns

threshold = 0.8

for i in range(len(stations)):
    G.add_node(stations[i])

    for j in range(i + 1, len(stations)):
        corr = correlation_matrix.iloc[i, j]

        if pd.notna(corr) and corr > threshold:
            G.add_edge(
                stations[i],
                stations[j],
                weight=corr
            )

# 8. Tính các chỉ số trung tâm
deg_centrality = nx.degree_centrality(G)
bet_centrality = nx.betweenness_centrality(G)

# Kích thước nút theo Degree Centrality
node_sizes = [
    v * 3000 + 1000
    for v in deg_centrality.values()
]

# Độ dày cạnh theo trọng số tương quan
edges = list(G.edges(data=True))
edge_widths = [
    d['weight'] * 3
    for u, v, d in edges
]

# Nhãn trọng số trên cạnh
edge_labels = {
    (u, v): f"{d['weight']:.2f}"
    for u, v, d in edges
}

# 9. Trực quan hóa mạng lưới
plt.figure(figsize=(18, 14))

pos = nx.circular_layout(G)

# Vẽ nút
# Thêm viền đen/xám đậm xung quanh nút
nodes = nx.draw_networkx_nodes(
    G, pos,
    node_size=node_sizes,
    node_color=list(bet_centrality.values()),
    cmap=plt.cm.YlOrRd,          # <--- Đổi bảng màu sang viridis để không bị tệp nền
    edgecolors='black',           # <--- Thêm viền đen xung quanh nút
    linewidths=1.5,               # <--- Độ dày của viền
    alpha=0.9
)

# Vẽ cạnh
nx.draw_networkx_edges(
    G,
    pos,
    width=edge_widths,
    edge_color='gray',
    alpha=0.6
)

# Vẽ nhãn tên trạm
nx.draw_networkx_labels(
    G,
    pos,
    font_size=9,
    font_weight='bold',
    font_family='sans-serif'
)

# Vẽ trọng số cạnh
if edge_labels:
    nx.draw_networkx_edge_labels(
        G,
        pos,
        edge_labels=edge_labels,
        font_size=7,
        font_color='darkblue',
        bbox=dict(
            boxstyle="round,pad=0.2",
            fc="white",
            ec="none",
            alpha=0.7
        )
    )

# Thanh màu Betweenness Centrality
if G.number_of_nodes() > 0:
    cbar = plt.colorbar(nodes, shrink=0.8)
    cbar.set_label(
        'Betweenness Centrality '
        '(Mức độ đóng vai trò cầu nối)',
        fontsize=11
    )

plt.title(
    "Mạng lưới Khí hậu Việt Nam: "
    "Kích thước nút = Degree, "
    "Màu sắc = Betweenness, "
    "Số trên đường = Trọng số tương quan",
    fontsize=13
)

plt.axis('off')
plt.tight_layout()
plt.show()

# 10. In các chỉ số mạng lưới
print("\n--- CÁC THÔNG SỐ CỦA MẠNG LƯỚI ---")

dc = nx.degree_centrality(G)

print("\n1. Degree Centrality - Top 3 trạm thời tiết phổ biến:")
for tram, diem in sorted(
    dc.items(),
    key=lambda x: x[1],
    reverse=True
)[:3]:
    print(f" - {tram}: {diem:.2f}")

bc = nx.betweenness_centrality(G)

print("\n2. Betweenness Centrality - Top 3 trạm:")
print("Chỉ số cao cho thấy trạm có tiềm năng đóng vai trò cầu nối giữa các nhóm trạm khí hậu trong mạng lưới.")

for tram, diem in sorted(
    bc.items(),
    key=lambda x: x[1],
    reverse=True
)[:3]:
    print(f" - {tram}: {diem:.2f}")

cc = nx.clustering(G)

print("\n3. Clustering Coefficient - Top 3 trạm:")
print("Chỉ số cao thể hiện trạm nằm ở giữa của 1 đới khí hậu.")

for tram, diem in sorted(
    cc.items(),
    key=lambda x: x[1],
    reverse=True
)[:3]:
    print(f" - {tram}: {diem:.2f}")
    # 1. Degree / Eigenvector / Katz Centrality (Trạm "chỉ huy" - Teleconnection hubs)
deg_c = nx.degree_centrality(G)
eig_c = nx.eigenvector_centrality(G, max_iter=1000, weight='weight')

# Tính hệ số alpha an toàn cho Katz Centrality (bắt buộc: alpha < 1 / lambda_max)
adj_matrix = nx.to_numpy_array(G, weight='weight')
max_eig = np.max(np.abs(np.linalg.eigvals(adj_matrix)))
alpha_katz = 0.85 / max_eig if max_eig > 0 else 0.1
katz_c = nx.katz_centrality(G, alpha=alpha_katz, beta=1.0, weight='weight')

# 2. Max Clique & k-Core (Tiểu vùng khí hậu đồng nhất)
all_cliques = list(nx.find_cliques(G))
max_clique_size = max(len(c) for c in all_cliques)
max_cliques = [c for c in all_cliques if len(c) == max_clique_size]

core_numbers = nx.core_number(G)
max_k = max(core_numbers.values())
main_k_core_nodes = list(nx.k_core(G, k=max_k).nodes())

# 3. Transitivity & Clustering (Tính ổn định & lan truyền cục bộ)
transitivity = nx.transitivity(G)
clustering_dict = nx.clustering(G)
avg_clustering = nx.average_clustering(G)

# 4. Assortativity, Redundancy & Reciprocity
assortativity = nx.degree_assortativity_coefficient(G)

# Redundancy (Độ dư thừa cấu trúc Burt: R_i = degree(i) - effective_size(i))
# Lọc giá trị NaN đối với các trạm cô lập (bậc = 0)
eff_size = nx.effective_size(G)
redundancy = {
    node: (G.degree(node) - eff_size[node]) if pd.notna(eff_size[node]) else 0.0
    for node in G.nodes()
}

# Reciprocity (Tính đối xứng hai chiều):
# - Trên đồ thị vô hướng G, Reciprocity luôn = 1.0 do tương quan đồng thời r(A,B) = r(B,A).
# - Để đo tính có hướng thực tế (trạm A hôm nay ảnh hưởng trạm B ngày mai), ta dựng thêm mạng trễ 1 ngày (Lag-1):
G_lag1 = nx.DiGraph()
G_lag1.add_nodes_from(stations)
for s1 in stations:
    for s2 in stations:
        if s1 != s2:
            lag_corr = weather_matrix[s1].iloc[:-1].reset_index(drop=True).corr(
                weather_matrix[s2].iloc[1:].reset_index(drop=True)
            )
            if pd.notna(lag_corr) and lag_corr > threshold:
                G_lag1.add_edge(s1, s2, weight=lag_corr)

reciprocity_undirected = nx.reciprocity(G.to_directed())
reciprocity_lag1 = nx.reciprocity(G_lag1)

# Tổng hợp kết quả ra DataFrame
df_network_metrics = pd.DataFrame({
    'Degree': pd.Series(deg_c),
    'Eigenvector': pd.Series(eig_c),
    'Katz': pd.Series(katz_c),
    'Clustering': pd.Series(clustering_dict),
    'k-Core': pd.Series(core_numbers),
    'Redundancy': pd.Series(redundancy)
}).sort_values(by='Eigenvector', ascending=False)

print("=== BẢNG CHỈ SỐ MẠNG LƯỚI TRẠM KHÍ HẬU ===")
print(df_network_metrics.round(3))
print(f"\n- Max Clique (kích thước = {max_clique_size}): {max_cliques[0]}")
print(f"- Main k-Core (k = {max_k}): {main_k_core_nodes}")
print(f"- Transitivity toàn mạng: {transitivity:.3f} | Avg Clustering: {avg_clustering:.3f}")
print(f"- Degree Assortativity: {assortativity:.3f}")
print(f"- Reciprocity (Vô hướng): {reciprocity_undirected:.3f} | Reciprocity (Có hướng trễ 1 ngày): {reciprocity_lag1:.3f}")


# %%
# 1. Đọc dữ liệu từ file CSV
df = pd.read_csv('weather_data.csv')

# 2. Lọc các cột cần thiết
df_clean = df[['DATE', 'NAME', 'TAVG']].copy()

# 3. Chuyển cột DATE sang datetime
# Định dạng ngày/tháng/năm: DD/MM/YYYY
df_clean['DATE'] = pd.to_datetime(
    df_clean['DATE'],
    format='%d/%m/%Y',
    errors='coerce'
)

# Loại bỏ những dòng có ngày không hợp lệ
df_clean = df_clean.dropna(subset=['DATE'])

# Chuyển TAVG thành dữ liệu số
df_clean['TAVG'] = pd.to_numeric(
    df_clean['TAVG'],
    errors='coerce'
)

# Loại bỏ những dòng thiếu tên trạm
df_clean = df_clean.dropna(subset=['NAME'])

# 4. Tạo ma trận dữ liệu
weather_matrix = df_clean.pivot_table(
    index='DATE',
    columns='NAME',
    values='TAVG',
    aggfunc='mean'
)

# 5. Xử lý dữ liệu thiếu
weather_matrix = weather_matrix.interpolate(method='linear')
weather_matrix = weather_matrix.dropna()

# Kiểm tra dữ liệu trước khi tính tương quan
if weather_matrix.empty or weather_matrix.shape[1] < 2:
    raise ValueError(
        "Không đủ dữ liệu hợp lệ để xây dựng mạng lưới. "
        "Hãy kiểm tra cột DATE, NAME và TAVG."
    )

# 6. Tính ma trận tương quan Pearson
correlation_matrix = weather_matrix.corr()

# 7. Xây dựng đồ thị mạng lưới
G = nx.Graph()
stations = correlation_matrix.columns

threshold = 0.8

for i in range(len(stations)):
    G.add_node(stations[i])

    for j in range(i + 1, len(stations)):
        corr = correlation_matrix.iloc[i, j]

        if pd.notna(corr) and corr > threshold:
            G.add_edge(
                stations[i],
                stations[j],
                weight=corr
            )

# 8. Tính các chỉ số trung tâm
deg_centrality = nx.degree_centrality(G)
bet_centrality = nx.betweenness_centrality(G)
edge_bet_centrality = nx.edge_betweenness_centrality(G) # <--- Fixed: Calculated edge betweenness centrality

# Kích thước nút theo Degree Centrality
node_sizes = [
    v * 3000 + 1000
    for v in deg_centrality.values()
]

# Độ dày cạnh theo trọng số tương quan
edges = list(G.edges(data=True))
# Độ dày cạnh theo Edge Betweenness Centrality
edge_widths = [
    edge_bet_centrality[(u, v)] * 20 + 0.5
    for u, v in G.edges()
]

# Nhãn trọng số trên cạnh
edge_labels = {
    (u, v): f"{d['weight']:.2f}"
    for u, v, d in edges
}

# 9. Trực quan hóa mạng lưới
plt.figure(figsize=(18, 14))

pos = nx.circular_layout(G)

# Vẽ nút
# Thêm viền đen/xám đậm xung quanh nút
nodes = nx.draw_networkx_nodes(
    G, pos,
    node_size=node_sizes,
    node_color=list(bet_centrality.values()),
    cmap=plt.cm.YlOrRd,          # <--- Đổi bảng màu sang viridis để không bị tệp nền
    edgecolors='black',           # <--- Thêm viền đen xung quanh nút
    linewidths=1.5,               # <--- Độ dày của viền
    alpha=0.9
)

# Vẽ cạnh
nx.draw_networkx_edges(
    G,
    pos,
    width=edge_widths,
    edge_color='gray',
    alpha=0.6
)

# Vẽ nhãn tên trạm
nx.draw_networkx_labels(
    G,
    pos,
    font_size=9,
    font_weight='bold',
    font_family='sans-serif'
)

# Vẽ trọng số cạnh
if edge_labels:
    nx.draw_networkx_edge_labels(
        G,
        pos,
        edge_labels=edge_labels,
        font_size=7,
        font_color='darkblue',
        bbox=dict(
            boxstyle="round,pad=0.2",
            fc="white",
            ec="none",
            alpha=0.7
        )
    )

# Thanh màu Betweenness Centrality
if G.number_of_nodes() > 0:
    cbar = plt.colorbar(nodes, shrink=0.8)
    cbar.set_label(
        'Betweenness Centrality '
        '(Mức độ đóng vai trò cầu nối)',
        fontsize=11
    )

plt.title(
    "Mạng lưới Khí hậu Việt Nam: "
    "Kích thước nút = Degree, "
    "Màu sắc = Betweenness, "
    "Số trên đường = Edge Betweenness",
    fontsize=13
)

plt.axis('off')
plt.tight_layout()
plt.show()

# 10. In các chỉ số mạng lưới
print("\n--- CÁC THÔNG SỐ CỦA MẠNG LƯỚI ---")

dc = nx.degree_centrality(G)

print("\n1. Degree Centrality - Top 3 trạm thời tiết phổ biến:")
for tram, diem in sorted(
    dc.items(),
    key=lambda x: x[1],
    reverse=True
)[:3]:
    print(f" - {tram}: {diem:.2f}")

bc = nx.betweenness_centrality(G)

print("\n2. Betweenness Centrality - Top 3 trạm:")
print("Chỉ số cao cho thấy trạm có tiềm năng đóng vai trò cầu nối giữa các nhóm trạm khí hậu trong mạng lưới.")

for tram, diem in sorted(
    bc.items(),
    key=lambda x: x[1],
    reverse=True
)[:3]:
    print(f" - {tram}: {diem:.2f}")

cc = nx.clustering(G)

print("\n3. Clustering Coefficient - Top 3 trạm:")
print("Chỉ số cao thể hiện trạm nằm ở giữa của 1 đới khí hậu.")

for tram, diem in sorted(
    cc.items(),
    key=lambda x: x[1],
    reverse=True
)[:3]:
    print(f" - {tram}: {diem:.2f}")
    # 4. Edge Betweenness Centrality - Top 3 cạnh
edge_bet_centrality = nx.edge_betweenness_centrality(G)

print("\n4. Edge Betweenness Centrality - Top 3 cạnh:")

for (tram1, tram2), diem in sorted(
    edge_bet_centrality.items(),
    key=lambda x: x[1],
    reverse=True
)[:3]:
    print(f" - {tram1} <-> {tram2}: {diem:.4f}")

# 11. Phân tích chuỗi thời gian nhiệt độ tại một trạm

# Chọn tên trạm cần phân tích
station_name = 'HA DONG, VM'

# Lọc dữ liệu của trạm được chọn
station_data = df_clean[
    df_clean['NAME'] == station_name
].copy()

# Loại bỏ các bản ghi thiếu nhiệt độ
station_data = station_data.dropna(subset=['TAVG'])

# Sắp xếp theo thời gian
station_data = station_data.sort_values('DATE')

# Nếu có nhiều bản ghi cùng ngày, lấy nhiệt độ trung bình
station_data = station_data.groupby(
    'DATE', as_index=False
)['TAVG'].mean()

# Vẽ biểu đồ Time Series
plt.figure(figsize=(16, 6))

plt.plot(
    station_data['DATE'],
    station_data['TAVG'],
    color='steelblue',
    linewidth=1.2,
    label='Nhiệt độ trung bình'
)

# Đường nhiệt độ trung bình của toàn bộ giai đoạn
mean_temp = station_data['TAVG'].mean()

plt.axhline(
    y=mean_temp,
    color='red',
    linestyle='--',
    linewidth=1.5,
    label=f'Nhiệt độ trung bình: {mean_temp:.2f}°'
)

plt.title(
    f'Biến thiên nhiệt độ theo thời gian tại trạm {station_name}',
    fontsize=14
)

plt.xlabel('Thời gian')
plt.ylabel('Nhiệt độ trung bình (°C)')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.4)
plt.tight_layout()
plt.show()

# Thống kê mô tả
print(f"\n--- THỐNG KÊ NHIỆT ĐỘ TẠI TRẠM {station_name} ---")
print(f"Số ngày có dữ liệu: {len(station_data)}")
print(f"Nhiệt độ trung bình: {station_data['TAVG'].mean():.2f} °C")
print(f"Nhiệt độ cao nhất: {station_data['TAVG'].max():.2f} °C")
print(f"Nhiệt độ thấp nhất: {station_data['TAVG'].min():.2f} °C")


# %%
# 1. Đọc dữ liệu từ file CSV
df = pd.read_csv('weather_data.csv')

# 2. Lọc các cột cần thiết
df_clean = df[['DATE', 'NAME', 'TAVG', 'TMAX']].copy()  # <-- THÊM 'TMAX' VÀO ĐÂY

# 3. Chuyển cột DATE sang datetime
df_clean['DATE'] = pd.to_datetime(
    df_clean['DATE'],
    format='%d/%m/%Y',
    errors='coerce'
)
df_clean = df_clean.dropna(subset=['DATE'])

# Chuyển TAVG và TMAX thành dữ liệu số
df_clean['TAVG'] = pd.to_numeric(df_clean['TAVG'], errors='coerce')
df_clean['TMAX'] = pd.to_numeric(df_clean['TMAX'], errors='coerce')  # <-- THÊM DÒNG NÀY

# Loại bỏ những dòng thiếu tên trạm
df_clean = df_clean.dropna(subset=['NAME'])
# 4. Tạo ma trận dữ liệu
weather_matrix = df_clean.pivot_table(
    index='DATE',
    columns='NAME',
    values='TAVG',
    aggfunc='mean'
)

# 5. Xử lý dữ liệu thiếu
weather_matrix = weather_matrix.interpolate(method='linear')
weather_matrix = weather_matrix.dropna()

# Kiểm tra dữ liệu trước khi tính tương quan
if weather_matrix.empty or weather_matrix.shape[1] < 2:
    raise ValueError(
        "Không đủ dữ liệu hợp lệ để xây dựng mạng lưới. "
        "Hãy kiểm tra cột DATE, NAME và TAVG."
    )

# 6. Tính ma trận tương quan Pearson
correlation_matrix = weather_matrix.corr()

# 7. Xây dựng đồ thị mạng lưới
G = nx.Graph()
stations = correlation_matrix.columns

threshold = 0.8

for i in range(len(stations)):
    G.add_node(stations[i])

    for j in range(i + 1, len(stations)):
        corr = correlation_matrix.iloc[i, j]

        if pd.notna(corr) and corr > threshold:
            G.add_edge(
                stations[i],
                stations[j],
                weight=corr
            )



# ==============================================================================
# 11. NATURAL VISIBILITY GRAPH (NVG) CHO TRẠM HÀ ĐÔNG (362 NGÀY - TMAX)
# ==============================================================================

# Tạo riêng ma trận TMAX để giữ nguyên weather_matrix (TAVG) ở trên
tmax_matrix = df_clean.pivot_table(
    index='DATE',
    columns='NAME',
    values='TMAX',
    aggfunc='mean'
)
tmax_matrix = tmax_matrix.interpolate(method='linear').dropna()

def build_natural_visibility_graph(series, dates=None):
    y = np.asarray(series, dtype=float)
    n = len(y)
    G_nvg = nx.Graph()

    for i in range(n):
        date_str = dates[i].strftime('%Y-%m-%d') if dates is not None else str(i)
        G_nvg.add_node(i, value=y[i], date=date_str)

    for i in range(n - 1):
        max_slope = -np.inf
        for j in range(i + 1, n):
            slope = (y[j] - y[i]) / (j - i)
            if slope > max_slope:
                G_nvg.add_edge(i, j)
                max_slope = slope

    return G_nvg

target_station = 'HA DONG, VM'
ts_hadong = tmax_matrix[target_station]
sub_n = len(ts_hadong)  # Toàn bộ 362 ngày trong năm
ts_sub = ts_hadong.iloc[:sub_n]
y_sub = ts_sub.values
dates_sub = ts_sub.index

G_nvg_hd = build_natural_visibility_graph(y_sub, dates_sub)
# Tìm nút có bậc (số tia tầm nhìn) lớn nhất
best_node, max_visible_days = max(G_nvg_hd.degree(), key=lambda x: x[1])
# Tìm nút có bậc (số tia tầm nhìn) lớn nhất
worst_node, min_visible_days = min(G_nvg_hd.degree(), key=lambda x: x[1])
# Truy xuất thông tin ngày và nhiệt độ của nút đó
info = G_nvg_hd.nodes[best_node]
info_worst = G_nvg_hd.nodes[worst_node]
print(f"Điểm tầm nhìn tốt nhất: Nút {best_node} | Ngày {info['date']} | Nhiệt độ: {info['value']}°C | Nhìn thấy: {max_visible_days} ngày")
print(f"Điểm tầm nhìn tệ nhất: Nút {worst_node} | Ngày {info_worst['date']} | Nhiệt độ: {info_worst['value']}°C | Nhìn thấy: {min_visible_days} ngày")
# Tính Degree Centrality cho toàn bộ các nút trong NVG
dc_nvg = nx.degree_centrality(G_nvg_hd)
all_worst_nodes = [n for n, d in G_nvg_hd.degree() if d == min_visible_days]
print(f"Tổng số ngày có cùng mức tầm nhìn tệ nhất ({min_visible_days} ngày): {len(all_worst_nodes)} ngày")

# In thông số NVG Hà Đông
nvg_deg = dict(G_nvg_hd.degree())
print(f"\n=== NATURAL VISIBILITY GRAPH ({target_station} - TMAX) ===")
print(f"Số nút: {G_nvg_hd.number_of_nodes()} | Số cạnh tầm nhìn: {G_nvg_hd.number_of_edges()}")
print("Top 5 ngày Hub (nhìn thấy nhiều ngày khác nhất):")
for idx, deg in sorted(nvg_deg.items(), key=lambda x: x[1], reverse=True)[:5]:
    print(f" - Ngày {dates_sub[idx].strftime('%d/%m/%Y')}: TMAX = {y_sub[idx]:.1f}°C | Degree = {deg}")
# Cách 1: Sắp xếp theo Degree tăng dần (ưu tiên nhiệt độ TMAX thấp nhất khi đồng hạng)
print("\nTop 5 ngày ít tầm nhìn nhất (bị che khuất sâu nhất):")
for idx, deg in sorted(nvg_deg.items(), key=lambda x: (x[1], y_sub[x[0]]))[:5]:
    print(f" - Ngày {dates_sub[idx].strftime('%d/%m/%Y')}: TMAX = {y_sub[idx]:.1f}°C | Degree = {deg}")
# Trực quan hóa NVG toàn năm
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(18, 11))

# Biểu đồ 1: Tia tầm nhìn toàn năm (362 ngày)
for u, v in G_nvg_hd.edges():
    ax1.plot([dates_sub[u], dates_sub[v]], [y_sub[u], y_sub[v]],
             color='steelblue', alpha=0.14, linewidth=0.6, zorder=1)

norm = plt.Normalize(vmin=15, vmax=40)
bar_colors = plt.cm.YlOrRd(norm(y_sub))
ax1.bar(dates_sub, y_sub, width=0.8, color=bar_colors, edgecolor='none', alpha=0.85, zorder=2)

ax1.axhline(37, color='darkorange', linestyle='--', linewidth=1, alpha=0.7, label='Ngưỡng nắng nóng gay gắt (37°C)')
ax1.axhline(39, color='crimson', linestyle='--', linewidth=1, alpha=0.8, label='Ngưỡng đặc biệt gay gắt (39°C)')

annotations_cfg = [
    (pd.Timestamp('2025-06-01'), (-32, 18), '01/06: 39.6°C'),
    (pd.Timestamp('2025-06-02'), (34, 8),  '02/06: 38.7°C'),
    (pd.Timestamp('2025-08-03'), (-34, 8),  '03/08: 38.6°C'),
    (pd.Timestamp('2025-08-04'), (34, 18), '04/08: 38.7°C'),
]

for dt, (dx, dy), text_label in annotations_cfg:
    if dt in ts_sub.index:
        val = ts_sub.loc[dt]
        ax1.annotate(
            text_label,
            xy=(dt, val),
            xytext=(dx, dy),
            textcoords='offset points',
            ha='center', fontsize=8.5, fontweight='bold', color='darkred',
            bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='darkred', alpha=0.85, lw=0.7),
            arrowprops=dict(arrowstyle='->', color='darkred', lw=0.9)
        )

ax1.xaxis.set_major_locator(mdates.MonthLocator())
ax1.xaxis.set_major_formatter(mdates.DateFormatter('%m/%Y'))
ax1.set_ylim(10, 44.5)
ax1.set_title(f"Tia tầm nhìn Natural Visibility toàn năm ({sub_n} ngày) - {target_station} (Nhiệt độ cao nhất ngày TMAX)", fontsize=13, fontweight='bold')
ax1.set_ylabel("Nhiệt độ TMAX (°C)")
ax1.set_xlabel("Thời gian (Tháng/Năm 2025)")
ax1.legend(loc='upper left')
ax1.grid(axis='y', linestyle=':', alpha=0.4)

# Biểu đồ 2: Cấu trúc mạng lưới NVG toàn năm
pos_nvg = nx.spring_layout(G_nvg_hd, seed=42, k=0.16)
nvg_sizes = [G_nvg_hd.degree(n) * 10 + 18 for n in G_nvg_hd.nodes()]
nvg_colors = [G_nvg_hd.nodes[n]['value'] for n in G_nvg_hd.nodes()]

nodes_plot = nx.draw_networkx_nodes(
    G_nvg_hd, pos_nvg, node_size=nvg_sizes, node_color=nvg_colors,
    cmap=plt.cm.coolwarm, ax=ax2, alpha=0.88
)
nx.draw_networkx_edges(G_nvg_hd, pos_nvg, alpha=0.14, edge_color='gray', ax=ax2)
plt.colorbar(nodes_plot, ax=ax2, label="Nhiệt độ TMAX (°C)")
ax2.set_title(f"Cấu trúc mạng lưới NVG toàn năm ({target_station} - TMAX) | Kích thước = Degree, Màu = Nhiệt độ", fontsize=13, fontweight='bold')
ax2.axis('off')

plt.tight_layout()
plt.show()


