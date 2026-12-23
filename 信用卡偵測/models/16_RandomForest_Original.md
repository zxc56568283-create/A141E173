# 16. 隨機森林（Random Forest） — 原始資料（Original，未重採樣）

## 1. 演算法與採樣說明
- **模型家族**：Bagging 集成
- **演算法特性**：結合多棵自助抽樣決策樹與隨機特徵子集投票，能顯著降低單一決策樹變異並提供穩健的異常偵測能力。
- **採樣策略（`Original`）**：保留訓練集原始類別分佈（正常 99.83% vs 盜刷 0.17%），反映模型在高度不平衡情境下的原生表現，通常 Precision 較高但 Recall 可能偏低。
- **訓練集樣本數**：正常 `227,451` 筆 / 異常 `394` 筆（測試集維持原始分佈：正常 `56,864` 筆 / 異常 `98` 筆）

## 2. 精簡程式碼

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score, confusion_matrix
)
from sklearn.ensemble import RandomForestClassifier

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

# 3. 訓練集採樣處理（Original）
# 原始資料不進行過採樣
X_res, y_res = X_train_s, y_train

# 4. 建立與訓練模型
model = RandomForestClassifier(n_estimators=100, max_depth=12, n_jobs=-1, random_state=42)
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
| Accuracy | `0.9996` |
| Precision（異常類） | `0.9412` |
| Recall（異常類） | `0.8163` |
| **F1-Score（異常類）** | **`0.8743`** |
| **ROC-AUC** | **`0.9786`** |
| **PR-AUC（Average Precision）** | **`0.8701`** |
| 訓練耗時（秒） | `9.17 s` |

**混淆矩陣（測試集 56,962 筆）：**
- True Negative (TN, 正常判正常)：`56,859`
- False Positive (FP, 正常誤報異常)：`5`
- False Negative (FN, 漏報盜刷)：`18`
- True Positive (TP, 成功抓出盜刷)：`80`
