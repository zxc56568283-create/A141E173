import json
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import ADASYN, SMOTE
from lightgbm import LGBMClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import AdaBoostClassifier, ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "creditcard.csv"
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)


ALGO_SPECS = [
    {
        "key": "LogisticRegression",
        "zh_name": "羅吉斯迴歸（Logistic Regression）",
        "family": "線性模型",
        "desc": "以線性組合搭配 Sigmoid 函數估計異常機率，訓練快速、可解釋性高，常作為異常偵測基準模型。",
        "import_line": "from sklearn.linear_model import LogisticRegression",
        "init_code": "LogisticRegression(max_iter=1000, random_state=42)",
        "factory": lambda: LogisticRegression(max_iter=1000, random_state=42),
    },
    {
        "key": "LinearSVC",
        "zh_name": "線性支持向量機（Linear SVC）",
        "family": "支持向量機",
        "desc": "透過最大化類別間邊界（Margin）建立線性超平面，對高維 PCA 特徵具良好區分力且運算速度快。",
        "import_line": "from sklearn.svm import LinearSVC",
        "init_code": "LinearSVC(max_iter=2000, dual='auto', random_state=42)",
        "factory": lambda: LinearSVC(max_iter=2000, dual="auto", random_state=42),
    },
    {
        "key": "GaussianNB",
        "zh_name": "高斯單純貝氏（Gaussian Naive Bayes）",
        "family": "機率生成模型",
        "desc": "假設各特徵條件獨立且服從常態分佈，推論極快；在極度不平衡資料中傾向提高召回率但誤報偏高。",
        "import_line": "from sklearn.naive_bayes import GaussianNB",
        "init_code": "GaussianNB()",
        "factory": lambda: GaussianNB(),
    },
    {
        "key": "LDA",
        "zh_name": "線性判別分析（Linear Discriminant Analysis）",
        "family": "判別分析",
        "desc": "假設兩類別共變異矩陣相同，透過投影最大化類間變異與類內變異比值，特別適合連續型 PCA 特徵。",
        "import_line": "from sklearn.discriminant_analysis import LinearDiscriminantAnalysis",
        "init_code": "LinearDiscriminantAnalysis()",
        "factory": lambda: LinearDiscriminantAnalysis(),
    },
    {
        "key": "DecisionTree",
        "zh_name": "決策樹（Decision Tree）",
        "family": "單一樹模型",
        "desc": "以遞迴特徵切分建立規則樹，可捕捉非線性交互作用；限制最大深度（max_depth=10）以避免過度擬合。",
        "import_line": "from sklearn.tree import DecisionTreeClassifier",
        "init_code": "DecisionTreeClassifier(max_depth=10, random_state=42)",
        "factory": lambda: DecisionTreeClassifier(max_depth=10, random_state=42),
    },
    {
        "key": "RandomForest",
        "zh_name": "隨機森林（Random Forest）",
        "family": "Bagging 集成",
        "desc": "結合多棵自助抽樣決策樹與隨機特徵子集投票，能顯著降低單一決策樹變異並提供穩健的異常偵測能力。",
        "import_line": "from sklearn.ensemble import RandomForestClassifier",
        "init_code": "RandomForestClassifier(n_estimators=100, max_depth=12, n_jobs=-1, random_state=42)",
        "factory": lambda: RandomForestClassifier(n_estimators=100, max_depth=12, n_jobs=-1, random_state=42),
    },
    {
        "key": "ExtraTrees",
        "zh_name": "極端隨機樹（Extra Trees）",
        "family": "Bagging 集成",
        "desc": "在節點切分時進一步隨機選取切分門檻，訓練速度比隨機森林更快且對雜訊與過採樣樣本具備良好抗噪性。",
        "import_line": "from sklearn.ensemble import ExtraTreesClassifier",
        "init_code": "ExtraTreesClassifier(n_estimators=100, max_depth=12, n_jobs=-1, random_state=42)",
        "factory": lambda: ExtraTreesClassifier(n_estimators=100, max_depth=12, n_jobs=-1, random_state=42),
    },
    {
        "key": "AdaBoost",
        "zh_name": "自適應提升（AdaBoost）",
        "family": "Boosting 集成",
        "desc": "循序訓練弱分類器並提高誤判樣本權重，使模型專注於難辨識的邊界交易樣本。",
        "import_line": "from sklearn.ensemble import AdaBoostClassifier",
        "init_code": "AdaBoostClassifier(n_estimators=50, random_state=42)",
        "factory": lambda: AdaBoostClassifier(n_estimators=50, random_state=42),
    },
    {
        "key": "XGBoost",
        "zh_name": "極限梯度提升（XGBoost）",
        "family": "GBDT 集成",
        "desc": "結合二階梯度最佳化、L1/L2 正則化與直方圖加速（tree_method='hist'），在結構化表格異常偵測表現頂尖。",
        "import_line": "from xgboost import XGBClassifier",
        "init_code": "XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, tree_method='hist', eval_metric='logloss', n_jobs=-1, random_state=42)",
        "factory": lambda: XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            tree_method="hist",
            eval_metric="logloss",
            n_jobs=-1,
            random_state=42,
        ),
    },
    {
        "key": "LightGBM",
        "zh_name": "輕量級梯度提升（LightGBM）",
        "family": "GBDT 集成",
        "desc": "採用 Leaf-wise 生長策略與直方圖演算法，兼具極快訓練效率與高精準率，非常適合大規模交易詐欺偵測。",
        "import_line": "from lightgbm import LGBMClassifier",
        "init_code": "LGBMClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, n_jobs=-1, random_state=42, verbose=-1)",
        "factory": lambda: LGBMClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            n_jobs=-1,
            random_state=42,
            verbose=-1,
        ),
    },
]

SAMPLING_SPECS = [
    {
        "key": "Original",
        "zh_name": "原始資料（Original，未重採樣）",
        "desc": "保留訓練集原始類別分佈（正常 99.83% vs 盜刷 0.17%），反映模型在高度不平衡情境下的原生表現，通常 Precision 較高但 Recall 可能偏低。",
        "import_line": "",
        "resample_code": "# 原始資料不進行過採樣\nX_res, y_res = X_train_s, y_train",
    },
    {
        "key": "SMOTE",
        "zh_name": "SMOTE 過採樣",
        "desc": "僅在訓練集使用 SMOTE（Synthetic Minority Over-sampling Technique），於少數類近鄰間線性插值合成新異常樣本至 1:1，提升模型對盜刷樣本的敏感度（Recall）。",
        "import_line": "from imblearn.over_sampling import SMOTE",
        "resample_code": "X_res, y_res = SMOTE(random_state=42).fit_resample(X_train_s, y_train)",
    },
    {
        "key": "ADASYN",
        "zh_name": "ADASYN 自適應過採樣",
        "desc": "僅在訓練集使用 ADASYN（Adaptive Synthetic Sampling），依少數類周圍多數類密度動態決定合成數量，重點強化決策邊界上較難分類的異常樣本。",
        "import_line": "from imblearn.over_sampling import ADASYN",
        "resample_code": "X_res, y_res = ADASYN(random_state=42).fit_resample(X_train_s, y_train)",
    },
]


def get_scores(model, X_test):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X_test)[:, 1]
    if hasattr(model, "decision_function"):
        return model.decision_function(X_test)
    return model.predict(X_test).astype(float)


def write_model_markdown(idx: int, algo: dict, samp: dict, res: dict, train_counts: dict):
    fname = f"{idx:02d}_{algo['key']}_{samp['key']}.md"
    fpath = MODELS_DIR / fname

    extra_import = f"\n{samp['import_line']}" if samp["import_line"] else ""
    code = f"""import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score, confusion_matrix
)
{algo['import_line']}{extra_import}

# 1. 載入資料集並進行分層切分（避免資料洩漏）
df = pd.read_csv("../creditcard.csv")
X, y = df.drop(columns=["Class"]), df["Class"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# 2. 特徵標準化（僅以訓練集擬合）
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# 3. 訓練集採樣處理（{samp['key']}）
{samp['resample_code']}

# 4. 建立與訓練模型
model = {algo['init_code']}
model.fit(X_res, y_res)

# 5. 於原始不平衡測試集評估
y_pred = model.predict(X_test_s)
y_score = (
    model.predict_proba(X_test_s)[:, 1]
    if hasattr(model, "predict_proba")
    else model.decision_function(X_test_s)
)

print("Accuracy :", f"{{accuracy_score(y_test, y_pred):.4f}}")
print("Precision:", f"{{precision_score(y_test, y_pred, zero_division=0):.4f}}")
print("Recall   :", f"{{recall_score(y_test, y_pred, zero_division=0):.4f}}")
print("F1-Score :", f"{{f1_score(y_test, y_pred, zero_division=0):.4f}}")
print("ROC-AUC  :", f"{{roc_auc_score(y_test, y_score):.4f}}")
print("PR-AUC   :", f"{{average_precision_score(y_test, y_score):.4f}}")
print("Confusion Matrix:\\n", confusion_matrix(y_test, y_pred))
"""

    md = f"""# {idx:02d}. {algo['zh_name']} — {samp['zh_name']}

## 1. 演算法與採樣說明
- **模型家族**：{algo['family']}
- **演算法特性**：{algo['desc']}
- **採樣策略（`{samp['key']}`）**：{samp['desc']}
- **訓練集樣本數**：正常 `{train_counts[0]:,}` 筆 / 異常 `{train_counts[1]:,}` 筆（測試集維持原始分佈：正常 `56,864` 筆 / 異常 `98` 筆）

## 2. 精簡程式碼

```python
{code.strip()}
```

## 3. 實測執行結果

| 評估指標 | 數值 |
|---|---:|
| Accuracy | `{res['accuracy']:.4f}` |
| Precision（異常類） | `{res['precision']:.4f}` |
| Recall（異常類） | `{res['recall']:.4f}` |
| **F1-Score（異常類）** | **`{res['f1']:.4f}`** |
| **ROC-AUC** | **`{res['roc_auc']:.4f}`** |
| **PR-AUC（Average Precision）** | **`{res['pr_auc']:.4f}`** |
| 訓練耗時（秒） | `{res['train_sec']:.2f} s` |

**混淆矩陣（測試集 56,962 筆）：**
- True Negative (TN, 正常判正常)：`{res['tn']:,}`
- False Positive (FP, 正常誤報異常)：`{res['fp']:,}`
- False Negative (FN, 漏報盜刷)：`{res['fn']:,}`
- True Positive (TP, 成功抓出盜刷)：`{res['tp']:,}`
"""
    fpath.write_text(md, encoding="utf-8")
    return fname


def plot_comparison(df_res: pd.DataFrame):
    plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    algos = [a["key"] for a in ALGO_SPECS]
    samps = ["Original", "SMOTE", "ADASYN"]
    colors = {"Original": "#1D5B9E", "SMOTE": "#0E8A8A", "ADASYN": "#D97706"}

    fig, axes = plt.subplots(1, 3, figsize=(18, 6), dpi=150)
    metrics = [("pr_auc", "PR-AUC（異常偵測核心指標）"), ("f1", "F1-Score（精準與召回平衡）"), ("recall", "Recall（盜刷抓出率）")]

    x = np.arange(len(algos))
    width = 0.26

    for ax, (metric, title) in zip(axes, metrics):
        for s_idx, s in enumerate(samps):
            sub = df_res[df_res["sampling"] == s].set_index("algorithm")
            vals = [sub.loc[a, metric] for a in algos]
            ax.barh(x + (s_idx - 1) * width, vals, height=width, label=s, color=colors[s], alpha=0.92)
        ax.set_yticks(x)
        ax.set_yticklabels(algos, fontsize=9.5)
        ax.invert_yaxis()
        ax.set_xlim(0, 1.05)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        ax.legend(loc="lower right", fontsize=9)

    fig.suptitle("信用卡異常偵測：30 隻演算法（10 分類器 × Original / SMOTE / ADASYN）績效比較", fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_png = BASE_DIR / "comparison_charts.png"
    plt.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved chart: {out_png}")


def write_summary_readme(df_res: pd.DataFrame, sample_meta: dict):
    top_pr = df_res.sort_values("pr_auc", ascending=False).head(5)
    top_f1 = df_res.sort_values("f1", ascending=False).head(5)
    top_rec = df_res.sort_values("recall", ascending=False).head(5)

    lines = [
        "# 信用卡盜刷異常偵測：30 隻演算法實測分析（Original / SMOTE / ADASYN）",
        "",
        "## 一、資料集與實驗設計",
        "- **資料集**：OpenML Credit Card Fraud Detection（`data_id=1597`，本地檔 `creditcard.csv`，共 `284,807` 筆交易、`29` 個特徵 `V1`–`V28` + `Amount`）",
        "- **類別分佈**：正常交易 `284,315` 筆（`99.827%`）vs 盜刷異常 `492` 筆（`0.173%`），極度不平衡比約 `578 : 1`",
        "- **無資料洩漏切分**：分層切分 `80%` 訓練集（`227,845` 筆，異常 `394` 筆）與 `20%` 測試集（`56,962` 筆，異常 `98` 筆）；`StandardScaler`、**SMOTE** 與 **ADASYN** **皆僅套用於訓練集**，測試集完全保持真實不平衡分佈。",
        "- **採樣後訓練集規模**：",
        f"  - `Original`：正常 `{sample_meta['Original'][0]:,}` / 異常 `{sample_meta['Original'][1]:,}`",
        f"  - `SMOTE`：正常 `{sample_meta['SMOTE'][0]:,}` / 異常 `{sample_meta['SMOTE'][1]:,}`",
        f"  - `ADASYN`：正常 `{sample_meta['ADASYN'][0]:,}` / 異常 `{sample_meta['ADASYN'][1]:,}`",
        "- **重現資料集**：因 `creditcard.csv` 達 `141.96 MB` 超過 GitHub 單檔 `100 MB` 上限，已排除於版控外；可執行 `python download_dataset.py` 一鍵下載。",
        "",
        "## 二、30 隻演算法績效總表（依 PR-AUC 由高至低排序）",
        "",
        "![30 隻演算法績效比較圖](comparison_charts.png)",
        "",
        "| 排名 | 編號 | 演算法 | 採樣策略 | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | TP | FP | FN | 耗時(s) | 說明與程式碼 |",
        "|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]

    ranked = df_res.sort_values(["pr_auc", "f1"], ascending=[False, False]).reset_index(drop=True)
    for rank, row in ranked.iterrows():
        md_link = f"[{row['md_file']}](models/{row['md_file']})"
        lines.append(
            f"| {rank + 1} | {int(row['id']):02d} | `{row['algorithm']}` | `{row['sampling']}` | "
            f"{row['precision']:.4f} | {row['recall']:.4f} | **{row['f1']:.4f}** | "
            f"{row['roc_auc']:.4f} | **{row['pr_auc']:.4f}** | "
            f"{int(row['tp'])} | {int(row['fp'])} | {int(row['fn'])} | {row['train_sec']:.2f} | {md_link} |"
        )

    lines.extend([
        "",
        "## 三、關鍵觀察與實測結論",
        "",
        f"1. **PR-AUC（不平衡異常偵測最關鍵指標）前三名**：",
    ])
    for _, r in top_pr.head(3).iterrows():
        lines.append(f"   - `{r['algorithm']} ({r['sampling']})`：PR-AUC = **{r['pr_auc']:.4f}**，F1 = `{r['f1']:.4f}`，Recall = `{r['recall']:.4f}`，Precision = `{r['precision']:.4f}`")

    lines.append("2. **F1-Score 最佳前三名**：")
    for _, r in top_f1.head(3).iterrows():
        lines.append(f"   - `{r['algorithm']} ({r['sampling']})`：F1 = **{r['f1']:.4f}**（Precision = `{r['precision']:.4f}`，Recall = `{r['recall']:.4f}`）")

    lines.append("3. **Recall（盜刷抓出率）最高前三名**：")
    for _, r in top_rec.head(3).iterrows():
        lines.append(f"   - `{r['algorithm']} ({r['sampling']})`：Recall = **{r['recall']:.4f}**（TP = `{int(r['tp'])}/98`，FP = `{int(r['fp']):,}`）")

    lines.extend([
        "4. **Original vs. SMOTE vs. ADASYN 比較洞察**：",
        "   - **原始資料（Original）**：樹集成模型（`XGBoost`、`RandomForest`、`ExtraTrees`、`LightGBM`）在未重採樣下通常具備最高的 Precision 與 PR-AUC，誤報（FP）最少。",
        "   - **SMOTE 過採樣**：能大幅拉高線性模型（`LogisticRegression`、`LinearSVC`、`LDA`）與樹模型的 Recall，讓更多盜刷被抓出，但會伴隨誤報數（FP）上升。",
        "   - **ADASYN 自適應過採樣**：聚焦於決策邊界上的難分樣本，通常可進一步推升 Recall，但也容易在邊界產生更多假陽性（FP），因此 Precision 往往略低於 SMOTE。",
        "",
        "## 四、30 份獨立演算法 Markdown 清單（依編號排列）",
        "",
        "| 編號 | 演算法 | 原始資料 (Original) | SMOTE 過採樣 | ADASYN 過採樣 |",
        "|---:|---|---|---|---|",
    ])

    by_id = df_res.sort_values("id")
    for a_idx, algo in enumerate(ALGO_SPECS):
        sub = by_id[by_id["algorithm"] == algo["key"]].set_index("sampling")
        orig_f = sub.loc["Original", "md_file"]
        smote_f = sub.loc["SMOTE", "md_file"]
        adasyn_f = sub.loc["ADASYN", "md_file"]
        lines.append(
            f"| {a_idx + 1} | **{algo['zh_name']}** | "
            f"[{orig_f}](models/{orig_f}) | "
            f"[{smote_f}](models/{smote_f}) | "
            f"[{adasyn_f}](models/{adasyn_f}) |"
        )

    lines.extend([
        "",
        "## 五、執行方式",
        "```bash",
        "# 1. 下載資料集",
        "python download_dataset.py",
        "# 2. 一次執行全部 30 隻模型並重新產出 CSV、圖表與 30 份 Markdown",
        "python run_30_models.py",
        "```",
    ])

    (BASE_DIR / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved summary: {BASE_DIR / 'README.md'}")


def main():
    t_total = time.perf_counter()
    print(f"Loading dataset: {CSV_PATH}")
    df = pd.read_csv(CSV_PATH)
    X = df.drop(columns=["Class"]).values.astype(np.float32)
    y = df["Class"].values.astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    print("Preparing datasets: Original, SMOTE, ADASYN...")
    t0 = time.perf_counter()
    X_smote, y_smote = SMOTE(random_state=42).fit_resample(X_train_s, y_train)
    print(f"  SMOTE done in {time.perf_counter() - t0:.2f}s -> shape={X_smote.shape}")

    t0 = time.perf_counter()
    X_adasyn, y_adasyn = ADASYN(random_state=42).fit_resample(X_train_s, y_train)
    print(f"  ADASYN done in {time.perf_counter() - t0:.2f}s -> shape={X_adasyn.shape}")

    datasets = {
        "Original": (X_train_s, y_train),
        "SMOTE": (X_smote, y_smote),
        "ADASYN": (X_adasyn, y_adasyn),
    }
    sample_meta = {
        k: {0: int(np.sum(v[1] == 0)), 1: int(np.sum(v[1] == 1))}
        for k, v in datasets.items()
    }

    results = []
    idx = 0
    for algo in ALGO_SPECS:
        for samp in SAMPLING_SPECS:
            idx += 1
            X_tr, y_tr = datasets[samp["key"]]
            model = algo["factory"]()
            t_start = time.perf_counter()
            model.fit(X_tr, y_tr)
            train_sec = time.perf_counter() - t_start

            y_pred = model.predict(X_test_s)
            y_score = get_scores(model, X_test_s)
            tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

            res = {
                "id": idx,
                "algorithm": algo["key"],
                "algorithm_zh": algo["zh_name"],
                "family": algo["family"],
                "sampling": samp["key"],
                "accuracy": float(accuracy_score(y_test, y_pred)),
                "precision": float(precision_score(y_test, y_pred, zero_division=0)),
                "recall": float(recall_score(y_test, y_pred, zero_division=0)),
                "f1": float(f1_score(y_test, y_pred, zero_division=0)),
                "roc_auc": float(roc_auc_score(y_test, y_score)),
                "pr_auc": float(average_precision_score(y_test, y_score)),
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
                "train_sec": round(train_sec, 2),
            }
            md_file = write_model_markdown(idx, algo, samp, res, sample_meta[samp["key"]])
            res["md_file"] = md_file
            results.append(res)
            print(
                f"[{idx:02d}/30] {algo['key']:18s} | {samp['key']:8s} | "
                f"P={res['precision']:.4f} R={res['recall']:.4f} F1={res['f1']:.4f} "
                f"ROC={res['roc_auc']:.4f} PR={res['pr_auc']:.4f} ({train_sec:.2f}s)"
            )

    df_res = pd.DataFrame(results)
    df_res.to_csv(BASE_DIR / "results_30_models.csv", index=False, encoding="utf-8-sig")
    (BASE_DIR / "results_30_models.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    plot_comparison(df_res)
    write_summary_readme(df_res, sample_meta)
    print(f"\nALL 30 MODELS COMPLETED in {time.perf_counter() - t_total:.2f}s!")


if __name__ == "__main__":
    main()
