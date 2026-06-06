import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.linear_model import (
    LinearRegression,
    RidgeCV,
    LassoCV,
    lasso_path
)

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

import matplotlib.pyplot as plt
import seaborn as sns

# ==================================================
# 1. 数据读取
# ==================================================

df = pd.read_csv("./data/train.csv")

if "Id" in df.columns:
    df.drop("Id", axis=1, inplace=True)

print(f"数据集维度：{df.shape}")

# ==================================================
# 2. 缺失值处理
# ==================================================

num_cols = df.select_dtypes(include=np.number).columns
cat_cols = df.select_dtypes(include="object").columns

num_imputer = SimpleImputer(strategy="median")
cat_imputer = SimpleImputer(strategy="most_frequent")

df[num_cols] = num_imputer.fit_transform(df[num_cols])
df[cat_cols] = cat_imputer.fit_transform(df[cat_cols])

# ==================================================
# 3. One-Hot编码
# ==================================================

df = pd.get_dummies(
    df,
    columns=cat_cols,
    drop_first=True
)

# ==================================================
# 4. 特征与标签
# ==================================================

X = df.drop("SalePrice", axis=1)
y = df["SalePrice"]

print("特征数：", X.shape[1])

# ==================================================
# 5. 划分训练集测试集
# ==================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ==================================================
# 6. 标准化
# （防止数据泄漏）
# ==================================================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ==================================================
# 7. 三种模型训练
# ==================================================

# ----------线性回归----------

lr = LinearRegression()
lr.fit(X_train, y_train)

# ----------岭回归----------

alphas = np.logspace(-4, 4, 200)

ridge = RidgeCV(
    alphas=alphas,
    cv=10
)

ridge.fit(X_train, y_train)

# ----------Lasso----------

lasso = LassoCV(
    alphas=None,
    cv=10,
    max_iter=50000,
    random_state=42,
    n_jobs=-1
)

lasso.fit(X_train, y_train)

print("\n最优Lasso α：", lasso.alpha_)
print("最优Ridge α：", ridge.alpha_)

# ==================================================
# 8. 模型预测
# ==================================================

y_pred_lr = lr.predict(X_test)
y_pred_ridge = ridge.predict(X_test)
y_pred_lasso = lasso.predict(X_test)

# ==================================================
# 9. 评价指标
# ==================================================

def evaluate_model(y_true, y_pred):

    return [
        round(
            np.sqrt(mean_squared_error(y_true, y_pred)), 2
        ),
        round(
            mean_absolute_error(y_true, y_pred), 2
        ),
        round(
            r2_score(y_true, y_pred), 4
        )
    ]


results = pd.DataFrame(
    {
        "Model": [
            "Linear Regression",
            "Ridge Regression",
            "Lasso Regression"
        ],
        "RMSE": [
            evaluate_model(y_test, y_pred_lr)[0],
            evaluate_model(y_test, y_pred_ridge)[0],
            evaluate_model(y_test, y_pred_lasso)[0]
        ],
        "MAE": [
            evaluate_model(y_test, y_pred_lr)[1],
            evaluate_model(y_test, y_pred_ridge)[1],
            evaluate_model(y_test, y_pred_lasso)[1]
        ],
        "R2": [
            evaluate_model(y_test, y_pred_lr)[2],
            evaluate_model(y_test, y_pred_ridge)[2],
            evaluate_model(y_test, y_pred_lasso)[2]
        ]
    }
)

print("\n模型比较结果：")
print(results)

results.to_csv(
    "model_comparison.csv",
    index=False
)

# ==================================================
# 10. Lasso特征选择
# ==================================================

coef = pd.Series(
    lasso.coef_,
    index=X.columns
)

important_coef = coef[
    coef != 0
].sort_values(
    key=np.abs,
    ascending=False
)

print("\n保留特征数量：",
      len(important_coef))

print("\nTop20重要特征：")
print(important_coef.head(20))

important_coef.to_csv(
    "lasso_feature_importance.csv"
)

# ==================================================
# 图1 房价分布
# ==================================================

plt.figure(figsize=(8,6))

sns.histplot(
    y,
    kde=True,
    bins=50
)

plt.title("Distribution of House Prices")

plt.tight_layout()

plt.savefig(
    "fig1_saleprice_dist.png",
    dpi=300
)

# ==================================================
# 图2 真实值VS预测值
# ==================================================

plt.figure(figsize=(8,6))

plt.scatter(
    y_test,
    y_pred_lasso,
    alpha=0.6
)

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    "r--"
)

plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")

plt.title("Actual vs Predicted")

plt.tight_layout()

plt.savefig(
    "fig2_pred_vs_actual.png",
    dpi=300
)

# ==================================================
# 图3 特征重要性
# ==================================================

top20 = important_coef.head(20)

plt.figure(figsize=(10,8))

top20.sort_values().plot.barh()

plt.title("Top 20 Important Features")

plt.xlabel("Coefficient")

plt.tight_layout()

plt.savefig(
    "fig3_feature_importance.png",
    dpi=300
)

# ==================================================
# 图4 Lasso路径图（论文加分）
# ==================================================

alphas_lasso, coefs_lasso, _ = lasso_path(
    X_train,
    y_train
)

plt.figure(figsize=(10,8))

for coef_l in coefs_lasso:
    plt.plot(
        np.log10(alphas_lasso),
        coef_l
    )

plt.xlabel("log(alpha)")
plt.ylabel("Coefficient")

plt.title("Lasso Regularization Path")

plt.tight_layout()

plt.savefig(
    "fig4_lasso_path.png",
    dpi=300
)

print("\n所有图表保存完成！")