import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing, make_circles
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, Ridge, Lasso, HuberRegressor, RANSACRegressor
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import r2_score

# 設定中文字體與簡報配色風格
plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei', 'PingFang TC', 'Noto Sans CJK TC', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')

# -------------------------------------------------------------
# 簡報圖 1：回歸特徵權重收縮 (Lasso vs Ridge) 與 穩健回歸原理 (Slide 3 & 4)
# -------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(15, 6), dpi=150)

# (1) 加州房價 Lasso vs Ridge 特徵係數對比
california = fetch_california_housing()
X_norm = StandardScaler().fit_transform(california.data)
y_norm = california.target

ridge = Ridge(alpha=100.0).fit(X_norm, y_norm)
lasso = Lasso(alpha=0.08).fit(X_norm, y_norm)

feat_names = california.feature_names
y_pos = np.arange(len(feat_names))
bar_width = 0.35

axes[0].barh(y_pos + bar_width/2, ridge.coef_, height=bar_width, label='Ridge (L2 縮小權重)', color='#2b5c8f', alpha=0.9)
axes[0].barh(y_pos - bar_width/2, lasso.coef_, height=bar_width, label='Lasso (L1 稀疏歸零)', color='#d95f02', alpha=0.9)
axes[0].set_yticks(y_pos)
axes[0].set_yticklabels(feat_names, fontsize=11)
axes[0].axvline(0, color='gray', linestyle='--', linewidth=0.8)
axes[0].set_title('加州房價：Ridge 與 Lasso 係數收縮特性對比', fontsize=13, fontweight='bold')
axes[0].set_xlabel('迴歸標準化係數 (Weight)', fontsize=11)
axes[0].legend(frameon=True, loc='lower right')

# (2) 穩健回歸運作機制視覺化
np.random.seed(42)
X_pts = np.linspace(0, 10, 60).reshape(-1, 1)
y_pts = 2.0 * X_pts.ravel() + 2.0 + np.random.normal(0, 1.2, 60)
# 植入離群值
X_out = np.array([2.0, 2.5, 3.0, 8.5, 9.0]).reshape(-1, 1)
y_out = np.array([26.0, 28.0, 25.0, 1.0, 2.0])
X_sim = np.vstack([X_pts, X_out])
y_sim = np.concatenate([y_pts, y_out])

ols_m = LinearRegression().fit(X_sim, y_sim)
huber_m = HuberRegressor().fit(X_sim, y_sim)
ransac_m = RANSACRegressor(random_state=42).fit(X_sim, y_sim)

line_x = np.linspace(0, 10, 200).reshape(-1, 1)
axes[1].scatter(X_pts, y_pts, color='#1f77b4', alpha=0.7, label='正常數據 (Inliers)')
axes[1].scatter(X_out, y_out, color='#d62728', marker='x', s=90, linewidth=2, label='人為離群值 (Outliers)')
axes[1].plot(line_x, ols_m.predict(line_x), 'k--', linewidth=2, label='OLS (被離群值拉偏)')
axes[1].plot(line_x, huber_m.predict(line_x), color='#ff7f0e', linewidth=2.5, label='Huber (分段平滑抑制)')
axes[1].plot(line_x, ransac_m.predict(line_x), color='#2ca02c', linewidth=2.5, label='RANSAC (選取最大內部點)')
axes[1].set_title('離群值影響：OLS vs Robust Regression', fontsize=13, fontweight='bold')
axes[1].set_xlabel('特徵 X', fontsize=11)
axes[1].set_ylabel('目標 Y', fontsize=11)
axes[1].legend(frameon=True, loc='upper left')

plt.tight_layout()
plt.savefig('slide_regression_comparison.png', bbox_inches='tight')
plt.show()

# -------------------------------------------------------------
# 簡報圖 2：幾何分群失效點對比 (K-Means vs DBSCAN on make_circles) (Slide 6)
# -------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=150)

X_circ, _ = make_circles(n_samples=600, factor=0.4, noise=0.06, random_state=42)

# K-Means 擬合
km_labels = KMeans(n_clusters=2, random_state=42, n_init='auto').fit_predict(X_circ)
# DBSCAN 擬合
db_labels = DBSCAN(eps=0.15, min_samples=5).fit_predict(X_circ)

ax1.scatter(X_circ[:, 0], X_circ[:, 1], c=km_labels, cmap='coolwarm', s=25, alpha=0.8)
ax1.set_title('K-Means 分群失敗：凸面歐氏距離劃分 (線性割平面)', fontsize=12, fontweight='bold')
ax1.set_xticks([]); ax1.set_yticks([])

ax2.scatter(X_circ[:, 0], X_circ[:, 1], c=db_labels, cmap='coolwarm', s=25, alpha=0.8)
ax2.set_title('DBSCAN 分群成功：基於密度連續性 (非凸流形辨識)', fontsize=12, fontweight='bold')
ax2.set_xticks([]); ax2.set_yticks([])

plt.tight_layout()
plt.savefig('slide_clustering_failure.png', bbox_inches='tight')
plt.show()