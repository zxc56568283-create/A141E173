# 11. 線性判別分析（Linear Discriminant Analysis） — SMOTE 過採樣

## 1. 演算法與採樣說明
- **模型家族**：判別分析
- **演算法特性**：假設兩類別共變異矩陣相同，透過投影最大化類間變異與類內變異比值，特別適合連續型 PCA 特徵。
- **採樣策略（`SMOTE`）**：僅在訓練集使用 SMOTE（Synthetic Minority Over-sampling Technique），於少數類近鄰間線性插值合成新異常樣本至 1:1，提升模型對盜刷樣本的敏感度（Recall）。
- **訓練集樣本數**：正常 `227,451` 筆 / 異常 `227,451` 筆（測試集維持原始分佈：正常 `56,864` 筆 / 異常 `98` 筆）

## 2. 精簡程式碼

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score, confusion_matrix
)
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from imblearn.over_sampling import SMOTE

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

# 3. 訓練集採樣處理（SMOTE）
X_res, y_res = SMOTE(random_state=42).fit_resample(X_train_s, y_train)

# 4. 建立與訓練模型
model = LinearDiscriminantAnalysis()
model.fit(X_res, y_res)

# 5. 於原始不平衡測試集評估
y_pred = model.predict(X_test_s)
y_score = (
    model.predict_proba(X_test_s)[:, 1]
    if hasattr(model, "predict_proba")
    else model.decision_function(X_test_s)
)

print("Accuracy :", f"{accuracy_score(y_test, y_pred):.4f}")
print("Precision:", f"{precision_score(y_test, y_pred, zero_division=0):.4f}")
print("Recall   :", f"{recall_score(y_test, y_pred, zero_division=0):.4f}")
print("F1-Score :", f"{f1_score(y_test, y_pred, zero_division=0):.4f}")
print("ROC-AUC  :", f"{roc_auc_score(y_test, y_score):.4f}")
print("PR-AUC   :", f"{average_precision_score(y_test, y_score):.4f}")
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
```

## 3. 實測執行結果

| 評估指標 | 數值 |
|---|---:|
| Accuracy | `0.9860` |
| Precision（異常類） | `0.0947` |
| Recall（異常類） | `0.8367` |
| **F1-Score（異常類）** | **`0.1701`** |
| **ROC-AUC** | **`0.9571`** |
| **PR-AUC（Average Precision）** | **`0.2790`** |
| 訓練耗時（秒） | `0.30 s` |

**混淆矩陣（測試集 56,962 筆）：**
- True Negative (TN, 正常判正常)：`56,080`
- False Positive (FP, 正常誤報異常)：`784`
- False Negative (FN, 漏報盜刷)：`16`
- True Positive (TP, 成功抓出盜刷)：`82`
