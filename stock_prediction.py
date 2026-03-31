"""
住友商事（8053.T）株価予測スクリプト
- Yahoo Finance から過去データを取得
- テクニカル指標を特徴量として生成
- LightGBM で翌営業日の終値騰落を予測
"""

import datetime
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import TimeSeriesSplit

warnings.filterwarnings("ignore")

# ── 1. データ取得 ─────────────────────────────────────────
TICKER = "8053.T"  # 住友商事
START = "2015-01-01"
END = datetime.date.today().isoformat()

print(f"[1] {TICKER} のデータを取得中 ({START} 〜 {END}) ...")
df = yf.download(TICKER, start=START, end=END, auto_adjust=True)
df = df.dropna()
print(f"    取得件数: {len(df)} 行\n")

# ── 2. テクニカル指標（特徴量） ───────────────────────────
print("[2] テクニカル指標を計算中 ...")


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    close = df["Close"].squeeze()
    high = df["High"].squeeze()
    low = df["Low"].squeeze()
    volume = df["Volume"].squeeze()

    # 移動平均
    for w in [5, 10, 25, 50, 75]:
        df[f"SMA_{w}"] = close.rolling(w).mean()
        df[f"SMA_{w}_ratio"] = close / df[f"SMA_{w}"]

    # ボリンジャーバンド (20日)
    sma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std()
    df["BB_upper"] = sma20 + 2 * std20
    df["BB_lower"] = sma20 - 2 * std20
    df["BB_width"] = (df["BB_upper"] - df["BB_lower"]) / sma20

    # RSI (14日)
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss
    df["RSI_14"] = 100 - 100 / (1 + rs)

    # MACD
    ema12 = close.ewm(span=12).mean()
    ema26 = close.ewm(span=26).mean()
    df["MACD"] = ema12 - ema26
    df["MACD_signal"] = df["MACD"].ewm(span=9).mean()
    df["MACD_hist"] = df["MACD"] - df["MACD_signal"]

    # 出来高変化率
    df["Volume_ratio"] = volume / volume.rolling(20).mean()

    # 日次リターン & ボラティリティ
    df["Return_1d"] = close.pct_change(1)
    df["Return_5d"] = close.pct_change(5)
    df["Volatility_20d"] = df["Return_1d"].rolling(20).std()

    # ATR (14日)
    tr = pd.concat(
        [high - low, (high - close.shift()).abs(), (low - close.shift()).abs()],
        axis=1,
    ).max(axis=1)
    df["ATR_14"] = tr.rolling(14).mean()

    return df


df = add_features(df)

# ── 3. 目的変数: 翌日の騰落 (1=上昇, 0=下落) ──────────────
df["Target"] = (df["Close"].squeeze().shift(-1) > df["Close"].squeeze()).astype(int)
df = df.dropna()
print(f"    特徴量数: {df.shape[1] - 6}\n")  # OHLCV + Target を除く

# ── 4. 学習・評価 ─────────────────────────────────────────
print("[3] LightGBM で学習・評価中 ...")

feature_cols = [
    c
    for c in df.columns
    if c not in ["Open", "High", "Low", "Close", "Volume", "Target"]
]
X = df[feature_cols].values
y = df["Target"].values

try:
    import lightgbm as lgb

    USE_LGB = True
except ImportError:
    from sklearn.ensemble import GradientBoostingClassifier

    USE_LGB = False
    print("    ※ LightGBM 未インストールのため sklearn GBM を使用")

tscv = TimeSeriesSplit(n_splits=5)
scores = []

for fold, (train_idx, test_idx) in enumerate(tscv.split(X), 1):
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    if USE_LGB:
        model = lgb.LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            verbose=-1,
        )
    else:
        model = GradientBoostingClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            random_state=42,
        )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    scores.append(acc)
    print(f"    Fold {fold}: Accuracy = {acc:.4f}")

print(f"\n    平均 Accuracy: {np.mean(scores):.4f} (±{np.std(scores):.4f})")

# ── 5. 全データで再学習 & 特徴量重要度 ────────────────────
if USE_LGB:
    final_model = lgb.LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbose=-1,
    )
else:
    final_model = GradientBoostingClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        random_state=42,
    )

final_model.fit(X, y)

importances = final_model.feature_importances_
feat_imp = pd.Series(importances, index=feature_cols).sort_values(ascending=False)

print("\n[4] 特徴量重要度 (Top 10):")
for name, imp in feat_imp.head(10).items():
    print(f"    {name:20s} : {imp:.4f}")

# ── 6. 翌営業日の予測 ─────────────────────────────────────
latest = X[-1].reshape(1, -1)
prob = final_model.predict_proba(latest)[0]
pred = final_model.predict(latest)[0]
direction = "上昇 ↑" if pred == 1 else "下落 ↓"
confidence = max(prob) * 100

print(f"\n[5] 翌営業日の予測: {direction} (確信度: {confidence:.1f}%)")
print("    ※ 投資判断の参考情報であり、利益を保証するものではありません。\n")

# ── 7. 可視化 ─────────────────────────────────────────────
fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

close = df["Close"].squeeze()

# 株価 + 移動平均
axes[0].plot(df.index, close, label="終値", linewidth=1)
axes[0].plot(df.index, df["SMA_25"].squeeze(), label="SMA25", alpha=0.7)
axes[0].plot(df.index, df["SMA_75"].squeeze(), label="SMA75", alpha=0.7)
axes[0].set_title(f"{TICKER} 住友商事 - 株価チャート")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# RSI
axes[1].plot(df.index, df["RSI_14"].squeeze(), color="purple", linewidth=1)
axes[1].axhline(70, color="red", linestyle="--", alpha=0.5)
axes[1].axhline(30, color="green", linestyle="--", alpha=0.5)
axes[1].set_title("RSI (14)")
axes[1].set_ylim(0, 100)
axes[1].grid(True, alpha=0.3)

# MACD
axes[2].plot(df.index, df["MACD"].squeeze(), label="MACD", linewidth=1)
axes[2].plot(df.index, df["MACD_signal"].squeeze(), label="Signal", linewidth=1)
axes[2].bar(df.index, df["MACD_hist"].squeeze(), alpha=0.3, label="Histogram")
axes[2].set_title("MACD")
axes[2].legend()
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("stock_prediction_chart.png", dpi=150)
print("[6] チャートを stock_prediction_chart.png に保存しました。")
