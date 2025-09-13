import polars as pl
import numpy as np
import joblib
import lightgbm as lgb

lgbm_model = joblib.load("bpm_pred_lgbm_model.joblib")
df = pl.read_csv("test.csv")

df = df.with_columns(
    (pl.col("MoodScore") * pl.col("RhythmScore")).alias("MoodRhythm"),
    (pl.col("LivePerformanceLikelihood") * pl.col("AudioLoudness")).alias("PerformanceIntensity"),
    (pl.col("RhythmScore") * pl.col("Energy")).alias("RhythmEnergy"),
    (pl.col("MoodScore") * pl.col("AcousticQuality")).alias("MoodAcoustic")
)

# 2. Polynomial Features
df = df.with_columns((pl.col("Energy") ** 2).alias("Energy_squared"))


# 5. Outlier Flags
# Add binary columns indicating if a value is an outlier for each feature
for col in [c for c in df.columns if c not in ["id"]]:
    mean = df[col].mean()
    std = df[col].std()
    df = df.with_columns(
        ((pl.col(col) - mean).abs() > 3 * std).alias(f"{col}_is_outlier")
    )

# 6. Ratios
df = df.with_columns((pl.col("Energy") / (pl.col("TrackDurationMs") + 1)).alias("Energy_per_Duration"))

# 8. Log Transformations
log_transform_cols = [
    "AudioLoudness",
    "VocalContent",
    "AcousticQuality",
    "InstrumentalScore",
    "LivePerformanceLikelihood"
]

for col_name in log_transform_cols:
    # If the column contains negative values, use log1p(abs(x)) * sign(x)
    if df[col_name].min() <= 0:
        df = df.with_columns(
            (pl.col(col_name).abs().log1p() * pl.col(col_name).sign()).alias(f"log_{col_name}")
        )
    else:
        df = df.with_columns(
            (pl.col(col_name).log1p()).alias(f"log_{col_name}")
        )

# 9. Temporal Features
df = df.with_columns(
    (pl.col("TrackDurationMs") / 60000).alias("TrackDurationMinutes")
)

input_df = df.drop(['id'])
predictions = lgbm_model.predict(input_df)
submission = pl.DataFrame({
    'id': df['id'],
    'BeatsPerMinute': predictions
})
print(submission)
