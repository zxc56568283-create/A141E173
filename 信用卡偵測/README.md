# 信用卡盜刷異常偵測：30 隻演算法實測分析（Original / SMOTE / ADASYN）

## 一、資料集與實驗設計
- **資料集**：OpenML Credit Card Fraud Detection（`data_id=1597`，本地檔 `creditcard.csv`，共 `284,807` 筆交易、`29` 個特徵 `V1`–`V28` + `Amount`）
- **類別分佈**：正常交易 `284,315` 筆（`99.827%`）vs 盜刷異常 `492` 筆（`0.173%`），極度不平衡比約 `578 : 1`
- **無資料洩漏切分**：分層切分 `80%` 訓練集（`227,845` 筆，異常 `394` 筆）與 `20%` 測試集（`56,962` 筆，異常 `98` 筆）；`StandardScaler`、**SMOTE** 與 **ADASYN** **皆僅套用於訓練集**，測試集完全保持真實不平衡分佈。
- **採樣後訓練集規模**：
  - `Original`：正常 `227,451` / 異常 `394`
  - `SMOTE`：正常 `227,451` / 異常 `227,451`
  - `ADASYN`：正常 `227,451` / 異常 `227,468`
- **重現資料集**：因 `creditcard.csv` 達 `141.96 MB` 超過 GitHub 單檔 `100 MB` 上限，已排除於版控外；可執行 `python download_dataset.py` 一鍵下載。

## 二、30 隻演算法績效總表（依 PR-AUC 由高至低排序）

![30 隻演算法績效比較圖](comparison_charts.png)

| 排名 | 編號 | 演算法 | 採樣策略 | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | TP | FP | FN | 耗時(s) | 說明與程式碼 |
|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 16 | `RandomForest` | `Original` | 0.9412 | 0.8163 | **0.8743** | 0.9786 | **0.8701** | 80 | 5 | 18 | 9.17 | [16_RandomForest_Original.md](models/16_RandomForest_Original.md) |
| 2 | 20 | `ExtraTrees` | `SMOTE` | 0.4574 | 0.8776 | **0.6014** | 0.9816 | **0.8572** | 86 | 102 | 12 | 5.99 | [20_ExtraTrees_SMOTE.md](models/20_ExtraTrees_SMOTE.md) |
| 3 | 19 | `ExtraTrees` | `Original` | 0.9733 | 0.7449 | **0.8439** | 0.9798 | **0.8557** | 73 | 2 | 25 | 2.47 | [19_ExtraTrees_Original.md](models/19_ExtraTrees_Original.md) |
| 4 | 29 | `LightGBM` | `SMOTE` | 0.3053 | 0.8878 | **0.4543** | 0.9784 | **0.8550** | 87 | 198 | 11 | 0.78 | [29_LightGBM_SMOTE.md](models/29_LightGBM_SMOTE.md) |
| 5 | 26 | `XGBoost` | `SMOTE` | 0.3413 | 0.8776 | **0.4914** | 0.9788 | **0.8463** | 86 | 166 | 12 | 1.31 | [26_XGBoost_SMOTE.md](models/26_XGBoost_SMOTE.md) |
| 6 | 25 | `XGBoost` | `Original` | 0.9176 | 0.7959 | **0.8525** | 0.9628 | **0.8364** | 78 | 7 | 20 | 0.78 | [25_XGBoost_Original.md](models/25_XGBoost_Original.md) |
| 7 | 17 | `RandomForest` | `SMOTE` | 0.5390 | 0.8469 | **0.6587** | 0.9833 | **0.8323** | 83 | 71 | 15 | 18.43 | [17_RandomForest_SMOTE.md](models/17_RandomForest_SMOTE.md) |
| 8 | 21 | `ExtraTrees` | `ADASYN` | 0.0826 | 0.8878 | **0.1512** | 0.9822 | **0.8317** | 87 | 966 | 11 | 6.01 | [21_ExtraTrees_ADASYN.md](models/21_ExtraTrees_ADASYN.md) |
| 9 | 27 | `XGBoost` | `ADASYN` | 0.2034 | 0.8469 | **0.3281** | 0.9789 | **0.8234** | 83 | 325 | 15 | 1.10 | [27_XGBoost_ADASYN.md](models/27_XGBoost_ADASYN.md) |
| 10 | 30 | `LightGBM` | `ADASYN` | 0.1882 | 0.8469 | **0.3080** | 0.9699 | **0.8062** | 83 | 358 | 15 | 0.72 | [30_LightGBM_ADASYN.md](models/30_LightGBM_ADASYN.md) |
| 11 | 23 | `AdaBoost` | `SMOTE` | 0.0459 | 0.9082 | **0.0873** | 0.9722 | **0.7761** | 89 | 1852 | 9 | 65.74 | [23_AdaBoost_SMOTE.md](models/23_AdaBoost_SMOTE.md) |
| 12 | 18 | `RandomForest` | `ADASYN` | 0.1967 | 0.8571 | **0.3200** | 0.9825 | **0.7673** | 84 | 343 | 14 | 16.15 | [18_RandomForest_ADASYN.md](models/18_RandomForest_ADASYN.md) |
| 13 | 04 | `LinearSVC` | `Original` | 0.8286 | 0.5918 | **0.6905** | 0.9430 | **0.7494** | 58 | 12 | 40 | 0.72 | [04_LinearSVC_Original.md](models/04_LinearSVC_Original.md) |
| 14 | 06 | `LinearSVC` | `ADASYN` | 0.0178 | 0.9184 | **0.0350** | 0.9743 | **0.7413** | 90 | 4953 | 8 | 3.33 | [06_LinearSVC_ADASYN.md](models/06_LinearSVC_ADASYN.md) |
| 15 | 01 | `LogisticRegression` | `Original` | 0.8289 | 0.6429 | **0.7241** | 0.9579 | **0.7400** | 63 | 13 | 35 | 0.33 | [01_LogisticRegression_Original.md](models/01_LogisticRegression_Original.md) |
| 16 | 05 | `LinearSVC` | `SMOTE` | 0.0645 | 0.9082 | **0.1205** | 0.9746 | **0.7293** | 89 | 1290 | 9 | 2.21 | [05_LinearSVC_SMOTE.md](models/05_LinearSVC_SMOTE.md) |
| 17 | 02 | `LogisticRegression` | `SMOTE` | 0.0558 | 0.9184 | **0.1053** | 0.9705 | **0.7222** | 90 | 1522 | 8 | 1.23 | [02_LogisticRegression_SMOTE.md](models/02_LogisticRegression_SMOTE.md) |
| 18 | 22 | `AdaBoost` | `Original` | 0.7184 | 0.7551 | **0.7363** | 0.9767 | **0.6946** | 74 | 29 | 24 | 31.28 | [22_AdaBoost_Original.md](models/22_AdaBoost_Original.md) |
| 19 | 10 | `LDA` | `Original` | 0.8229 | 0.8061 | **0.8144** | 0.9080 | **0.6661** | 79 | 17 | 19 | 0.14 | [10_LDA_Original.md](models/10_LDA_Original.md) |
| 20 | 03 | `LogisticRegression` | `ADASYN` | 0.0182 | 0.9286 | **0.0357** | 0.9726 | **0.6586** | 91 | 4915 | 7 | 1.15 | [03_LogisticRegression_ADASYN.md](models/03_LogisticRegression_ADASYN.md) |
| 21 | 13 | `DecisionTree` | `Original` | 0.8605 | 0.7551 | **0.8043** | 0.8196 | **0.6530** | 74 | 12 | 24 | 5.83 | [13_DecisionTree_Original.md](models/13_DecisionTree_Original.md) |
| 22 | 24 | `AdaBoost` | `ADASYN` | 0.0179 | 0.9388 | **0.0351** | 0.9716 | **0.5355** | 92 | 5052 | 6 | 66.79 | [24_AdaBoost_ADASYN.md](models/24_AdaBoost_ADASYN.md) |
| 23 | 28 | `LightGBM` | `Original` | 0.5614 | 0.6531 | **0.6038** | 0.7221 | **0.4554** | 64 | 50 | 34 | 0.41 | [28_LightGBM_Original.md](models/28_LightGBM_Original.md) |
| 24 | 14 | `DecisionTree` | `SMOTE` | 0.0729 | 0.8265 | **0.1340** | 0.8876 | **0.4212** | 81 | 1030 | 17 | 10.53 | [14_DecisionTree_SMOTE.md](models/14_DecisionTree_SMOTE.md) |
| 25 | 15 | `DecisionTree` | `ADASYN` | 0.0444 | 0.8673 | **0.0845** | 0.9014 | **0.2936** | 85 | 1828 | 13 | 10.08 | [15_DecisionTree_ADASYN.md](models/15_DecisionTree_ADASYN.md) |
| 26 | 11 | `LDA` | `SMOTE` | 0.0947 | 0.8367 | **0.1701** | 0.9571 | **0.2790** | 82 | 784 | 16 | 0.30 | [11_LDA_SMOTE.md](models/11_LDA_SMOTE.md) |
| 27 | 12 | `LDA` | `ADASYN` | 0.0149 | 0.9082 | **0.0294** | 0.9589 | **0.2296** | 89 | 5877 | 9 | 0.30 | [12_LDA_ADASYN.md](models/12_LDA_ADASYN.md) |
| 28 | 07 | `GaussianNB` | `Original` | 0.0587 | 0.8469 | **0.1099** | 0.9615 | **0.0679** | 83 | 1330 | 15 | 0.06 | [07_GaussianNB_Original.md](models/07_GaussianNB_Original.md) |
| 29 | 08 | `GaussianNB` | `SMOTE` | 0.0559 | 0.8776 | **0.1051** | 0.9619 | **0.0648** | 86 | 1452 | 12 | 0.08 | [08_GaussianNB_SMOTE.md](models/08_GaussianNB_SMOTE.md) |
| 30 | 09 | `GaussianNB` | `ADASYN` | 0.0350 | 0.8878 | **0.0673** | 0.9607 | **0.0581** | 87 | 2401 | 11 | 0.09 | [09_GaussianNB_ADASYN.md](models/09_GaussianNB_ADASYN.md) |

## 三、關鍵觀察與實測結論

1. **PR-AUC（不平衡異常偵測最關鍵指標）前三名**：
   - `RandomForest (Original)`：PR-AUC = **0.8701**，F1 = `0.8743`，Recall = `0.8163`，Precision = `0.9412`
   - `ExtraTrees (SMOTE)`：PR-AUC = **0.8572**，F1 = `0.6014`，Recall = `0.8776`，Precision = `0.4574`
   - `ExtraTrees (Original)`：PR-AUC = **0.8557**，F1 = `0.8439`，Recall = `0.7449`，Precision = `0.9733`
2. **F1-Score 最佳前三名**：
   - `RandomForest (Original)`：F1 = **0.8743**（Precision = `0.9412`，Recall = `0.8163`）
   - `XGBoost (Original)`：F1 = **0.8525**（Precision = `0.9176`，Recall = `0.7959`）
   - `ExtraTrees (Original)`：F1 = **0.8439**（Precision = `0.9733`，Recall = `0.7449`）
3. **Recall（盜刷抓出率）最高前三名**：
   - `AdaBoost (ADASYN)`：Recall = **0.9388**（TP = `92/98`，FP = `5,052`）
   - `LogisticRegression (ADASYN)`：Recall = **0.9286**（TP = `91/98`，FP = `4,915`）
   - `LinearSVC (ADASYN)`：Recall = **0.9184**（TP = `90/98`，FP = `4,953`）
4. **Original vs. SMOTE vs. ADASYN 比較洞察**：
   - **原始資料（Original）**：樹集成模型（`XGBoost`、`RandomForest`、`ExtraTrees`、`LightGBM`）在未重採樣下通常具備最高的 Precision 與 PR-AUC，誤報（FP）最少。
   - **SMOTE 過採樣**：能大幅拉高線性模型（`LogisticRegression`、`LinearSVC`、`LDA`）與樹模型的 Recall，讓更多盜刷被抓出，但會伴隨誤報數（FP）上升。
   - **ADASYN 自適應過採樣**：聚焦於決策邊界上的難分樣本，通常可進一步推升 Recall，但也容易在邊界產生更多假陽性（FP），因此 Precision 往往略低於 SMOTE。

## 四、30 份獨立演算法 Markdown 清單（依編號排列）

| 編號 | 演算法 | 原始資料 (Original) | SMOTE 過採樣 | ADASYN 過採樣 |
|---:|---|---|---|---|
| 1 | **羅吉斯迴歸（Logistic Regression）** | [01_LogisticRegression_Original.md](models/01_LogisticRegression_Original.md) | [02_LogisticRegression_SMOTE.md](models/02_LogisticRegression_SMOTE.md) | [03_LogisticRegression_ADASYN.md](models/03_LogisticRegression_ADASYN.md) |
| 2 | **線性支持向量機（Linear SVC）** | [04_LinearSVC_Original.md](models/04_LinearSVC_Original.md) | [05_LinearSVC_SMOTE.md](models/05_LinearSVC_SMOTE.md) | [06_LinearSVC_ADASYN.md](models/06_LinearSVC_ADASYN.md) |
| 3 | **高斯單純貝氏（Gaussian Naive Bayes）** | [07_GaussianNB_Original.md](models/07_GaussianNB_Original.md) | [08_GaussianNB_SMOTE.md](models/08_GaussianNB_SMOTE.md) | [09_GaussianNB_ADASYN.md](models/09_GaussianNB_ADASYN.md) |
| 4 | **線性判別分析（Linear Discriminant Analysis）** | [10_LDA_Original.md](models/10_LDA_Original.md) | [11_LDA_SMOTE.md](models/11_LDA_SMOTE.md) | [12_LDA_ADASYN.md](models/12_LDA_ADASYN.md) |
| 5 | **決策樹（Decision Tree）** | [13_DecisionTree_Original.md](models/13_DecisionTree_Original.md) | [14_DecisionTree_SMOTE.md](models/14_DecisionTree_SMOTE.md) | [15_DecisionTree_ADASYN.md](models/15_DecisionTree_ADASYN.md) |
| 6 | **隨機森林（Random Forest）** | [16_RandomForest_Original.md](models/16_RandomForest_Original.md) | [17_RandomForest_SMOTE.md](models/17_RandomForest_SMOTE.md) | [18_RandomForest_ADASYN.md](models/18_RandomForest_ADASYN.md) |
| 7 | **極端隨機樹（Extra Trees）** | [19_ExtraTrees_Original.md](models/19_ExtraTrees_Original.md) | [20_ExtraTrees_SMOTE.md](models/20_ExtraTrees_SMOTE.md) | [21_ExtraTrees_ADASYN.md](models/21_ExtraTrees_ADASYN.md) |
| 8 | **自適應提升（AdaBoost）** | [22_AdaBoost_Original.md](models/22_AdaBoost_Original.md) | [23_AdaBoost_SMOTE.md](models/23_AdaBoost_SMOTE.md) | [24_AdaBoost_ADASYN.md](models/24_AdaBoost_ADASYN.md) |
| 9 | **極限梯度提升（XGBoost）** | [25_XGBoost_Original.md](models/25_XGBoost_Original.md) | [26_XGBoost_SMOTE.md](models/26_XGBoost_SMOTE.md) | [27_XGBoost_ADASYN.md](models/27_XGBoost_ADASYN.md) |
| 10 | **輕量級梯度提升（LightGBM）** | [28_LightGBM_Original.md](models/28_LightGBM_Original.md) | [29_LightGBM_SMOTE.md](models/29_LightGBM_SMOTE.md) | [30_LightGBM_ADASYN.md](models/30_LightGBM_ADASYN.md) |

## 五、執行方式
```bash
# 1. 下載資料集
python download_dataset.py
# 2. 一次執行全部 30 隻模型並重新產出 CSV、圖表與 30 份 Markdown
python run_30_models.py
```
