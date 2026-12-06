"""
[Tugas Pertemuan 11 - Business Intelligence / Data Mining]
Opsi B: Segmentasi Clustering (K-Means Clustering) pada Dataset StudentsPerformance
Pendekatan: CRISP-DM (Data Preparation, Model Construction, Model Evaluation, Business Interpretation)
"""

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)

# Konfigurasi visualisasi global
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 220
plt.rcParams["font.sans-serif"] = ["Segoe UI", "DejaVu Sans", "Arial"]
sns.set_theme(style="whitegrid", palette="Set2")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "StudentsPerformance.csv")
OUT_DIR = os.path.join(BASE_DIR, "outputs_p11")
os.makedirs(OUT_DIR, exist_ok=True)

# Palet warna konsisten untuk 3 kluster (0: Rendah/Merah, 1: Menengah/Biru, 2: Tinggi/Hijau)
CLUSTER_COLORS = {0: "#E15759", 1: "#4E79A7", 2: "#59A14F"}
CLUSTER_NAMES = {
    0: "Kluster 0: Performa Rendah (Prioritas Bimbingan)",
    1: "Kluster 1: Performa Menengah (Reguler)",
    2: "Kluster 2: Performa Tinggi (Unggulan)",
}
CLUSTER_SHORT = {
    0: "Kluster 0\n(Rendah)",
    1: "Kluster 1\n(Menengah)",
    2: "Kluster 2\n(Tinggi)",
}


def main():
    # =========================================================================
    # 1. DATA PREPARATION (CRISP-DM)
    # =========================================================================
    print("=" * 70)
    print("TAHAP 1: DATA PREPARATION")
    print("=" * 70)

    df = pd.read_csv(DATA_PATH)
    print(f"Ukuran Dataset: {df.shape[0]} baris x {df.shape[1]} kolom")
    print("\nTipe Data Atribut:")
    print(df.dtypes)

    # Cek missing values dan duplikasi
    missing = df.isnull().sum()
    duplicates = df.duplicated().sum()
    print("\nJumlah Missing Values per Kolom:")
    print(missing)
    print(f"\nJumlah Data Duplikat: {duplicates}")

    # Tangani missing values / duplikat jika ada (defensive pipeline)
    if missing.sum() > 0:
        df = df.dropna().reset_index(drop=True)
    if duplicates > 0:
        df = df.drop_duplicates().reset_index(drop=True)

    # Atur tipe data kategorikal secara eksplisit
    cat_cols = [
        "gender",
        "race/ethnicity",
        "parental level of education",
        "lunch",
        "test preparation course",
    ]
    for col in cat_cols:
        df[col] = df[col].astype("category")

    features = ["math score", "reading score", "writing score"]
    df["average_score"] = df[features].mean(axis=1)

    print("\nStatistik Deskriptif Fitur Numerik:")
    print(df[features + ["average_score"]].describe().round(2))

    # Cek outlier metode IQR (dipertahankan karena nilai ekstrem mencerminkan kondisi akademik nyata)
    print("\nPemeriksaan Outlier (Metode IQR):")
    for col in features:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_out = ((df[col] < lower) | (df[col] > upper)).sum()
        print(f"  - {col}: batas [{lower:.2f}, {upper:.2f}] -> {n_out} outlier (dipertahankan)")

    # Visualisasi EDA: Distribusi & Korelasi
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    # Panel 1: Boxplot distribusi nilai
    sns.boxplot(
        data=df[features],
        ax=axes[0],
        palette=["#4E79A7", "#F28E2B", "#59A14F"],
        width=0.55,
    )
    axes[0].set_title("Distribusi & Sebaran Nilai Ujian", fontweight="bold", fontsize=11)
    axes[0].set_ylabel("Skor (0 - 100)")
    axes[0].set_xticklabels(["Math", "Reading", "Writing"])

    # Panel 2: Histogram rata-rata skor
    sns.histplot(df["average_score"], bins=20, kde=True, color="#4E79A7", ax=axes[1])
    axes[1].axvline(df["average_score"].mean(), color="#E15759", linestyle="--", linewidth=1.8,
                    label=f"Rata-rata: {df['average_score'].mean():.1f}")
    axes[1].set_title("Distribusi Rata-rata Skor Siswa", fontweight="bold", fontsize=11)
    axes[1].set_xlabel("Rata-rata Skor")
    axes[1].set_ylabel("Jumlah Siswa")
    axes[1].legend(fontsize=9)

    # Panel 3: Heatmap korelasi antar nilai
    corr = df[features].corr()
    sns.heatmap(
        corr,
        annot=True,
        fmt=".3f",
        cmap="Blues",
        vmin=0.7,
        vmax=1.0,
        square=True,
        cbar_kws={"shrink": 0.8},
        xticklabels=["Math", "Reading", "Writing"],
        yticklabels=["Math", "Reading", "Writing"],
        ax=axes[2],
    )
    axes[2].set_title("Matriks Korelasi Antar Skor", fontweight="bold", fontsize=11)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "01_eda_distribusi_korelasi.png"), bbox_inches="tight")
    plt.close()

    # Standardisasi fitur dengan StandardScaler
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[features])

    # =========================================================================
    # 2. MODEL CONSTRUCTION & PENENTUAN K OPTIMAL
    # =========================================================================
    print("\n" + "=" * 70)
    print("TAHAP 2: MODEL CONSTRUCTION (EVALUASI K = 2..8)")
    print("=" * 70)

    eval_records = []
    for k in range(2, 9):
        km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42)
        labels = km.fit_predict(X_scaled)
        eval_records.append(
            {
                "K": k,
                "Inertia (WCSS)": round(km.inertia_, 2),
                "Silhouette Score": round(silhouette_score(X_scaled, labels), 4),
                "Davies-Bouldin Index": round(davies_bouldin_score(X_scaled, labels), 4),
                "Calinski-Harabasz Index": round(calinski_harabasz_score(X_scaled, labels), 2),
            }
        )

    eval_df = pd.DataFrame(eval_records)
    print(eval_df.to_string(index=False))
    eval_df.to_csv(os.path.join(OUT_DIR, "evaluasi_k.csv"), index=False)

    # Plot Elbow Method, Silhouette Score, & Calinski-Harabasz Index
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))

    # Elbow (WCSS)
    axes[0].plot(eval_df["K"], eval_df["Inertia (WCSS)"], marker="o", linewidth=2.2, color="#4E79A7")
    axes[0].axvline(3, color="#E15759", linestyle="--", linewidth=1.6, label="Optimal Elbow (K=3)")
    axes[0].scatter([3], [eval_df.loc[eval_df["K"] == 3, "Inertia (WCSS)"].values[0]],
                    color="#E15759", s=90, zorder=5)
    axes[0].set_title("Elbow Method (Inertia / WCSS)", fontweight="bold", fontsize=11)
    axes[0].set_xlabel("Jumlah Kluster (K)")
    axes[0].set_ylabel("Inertia (WCSS)")
    axes[0].set_xticks(eval_df["K"])
    axes[0].legend(fontsize=9)

    # Silhouette Score
    axes[1].plot(eval_df["K"], eval_df["Silhouette Score"], marker="s", linewidth=2.2, color="#59A14F")
    axes[1].axvline(3, color="#E15759", linestyle="--", linewidth=1.6, label="K=3 (Sil = 0.4060)")
    axes[1].scatter([3], [eval_df.loc[eval_df["K"] == 3, "Silhouette Score"].values[0]],
                    color="#E15759", s=90, zorder=5)
    axes[1].set_title("Silhouette Score vs K", fontweight="bold", fontsize=11)
    axes[1].set_xlabel("Jumlah Kluster (K)")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].set_xticks(eval_df["K"])
    axes[1].legend(fontsize=9)

    # Calinski-Harabasz Index
    axes[2].plot(eval_df["K"], eval_df["Calinski-Harabasz Index"], marker="^", linewidth=2.2, color="#F28E2B")
    axes[2].axvline(3, color="#E15759", linestyle="--", linewidth=1.6, label="Puncak CH (K=3)")
    axes[2].scatter([3], [eval_df.loc[eval_df["K"] == 3, "Calinski-Harabasz Index"].values[0]],
                    color="#E15759", s=90, zorder=5)
    axes[2].set_title("Calinski-Harabasz Index vs K", fontweight="bold", fontsize=11)
    axes[2].set_xlabel("Jumlah Kluster (K)")
    axes[2].set_ylabel("Calinski-Harabasz Index")
    axes[2].set_xticks(eval_df["K"])
    axes[2].legend(fontsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "02_evaluasi_k_optimal.png"), bbox_inches="tight")
    plt.close()

    # Bangun model final dengan K = 3
    best_k = 3
    final_model = KMeans(n_clusters=best_k, init="k-means++", n_init=10, random_state=42)
    raw_labels = final_model.fit_predict(X_scaled)

    # Urutkan ulang ID kluster berdasarkan rata-rata skor terendah -> tertinggi (0, 1, 2)
    temp_df = df.copy()
    temp_df["raw_cluster"] = raw_labels
    order = (
        temp_df.groupby("raw_cluster")["average_score"]
        .mean()
        .sort_values(ascending=True)
        .index.tolist()
    )
    label_map = {old_lbl: new_lbl for new_lbl, old_lbl in enumerate(order)}
    df["cluster"] = pd.Series(raw_labels).map(label_map).values
    df["segment_name"] = df["cluster"].map(CLUSTER_NAMES)

    # =========================================================================
    # 3. MODEL EVALUATION & PROFILING
    # =========================================================================
    print("\n" + "=" * 70)
    print("TAHAP 3: MODEL EVALUATION (K = 3)")
    print("=" * 70)

    profile = (
        df.groupby("cluster")
        .agg(
            Jumlah_Siswa=("math score", "count"),
            Math_Mean=("math score", "mean"),
            Reading_Mean=("reading score", "mean"),
            Writing_Mean=("writing score", "mean"),
            Avg_Score_Mean=("average_score", "mean"),
            Avg_Score_Min=("average_score", "min"),
            Avg_Score_Max=("average_score", "max"),
        )
        .round(2)
    )
    profile["Persentase (%)"] = (profile["Jumlah_Siswa"] / len(df) * 100).round(1)
    profile["Segmen"] = [CLUSTER_NAMES[i] for i in profile.index]
    print(profile.to_string())
    profile.to_csv(os.path.join(OUT_DIR, "profil_kluster.csv"))
    df.to_csv(os.path.join(OUT_DIR, "hasil_clustering_students.csv"), index=False)

    # Visualisasi Kluster (Scatter Math vs Reading + PCA 2D + Profil Rata-rata Skor)
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    df["PCA1"] = X_pca[:, 0]
    df["PCA2"] = X_pca[:, 1]
    centroids_orig = df.groupby("cluster")[features].mean()
    centroids_pca = pca.transform(scaler.transform(centroids_orig))

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    # Panel 1: Scatter Math vs Reading + Centroids
    for c in [0, 1, 2]:
        sub = df[df["cluster"] == c]
        axes[0].scatter(
            sub["math score"],
            sub["reading score"],
            c=CLUSTER_COLORS[c],
            label=f"Kluster {c} (n={len(sub)})",
            alpha=0.68,
            s=32,
            edgecolors="white",
            linewidth=0.4,
        )
    axes[0].scatter(
        centroids_orig["math score"],
        centroids_orig["reading score"],
        c="black",
        marker="X",
        s=180,
        label="Centroid",
        zorder=6,
    )
    axes[0].set_title("Sebaran Kluster: Math vs Reading Score", fontweight="bold", fontsize=11)
    axes[0].set_xlabel("Math Score")
    axes[0].set_ylabel("Reading Score")
    axes[0].legend(fontsize=8.5, loc="upper left")

    # Panel 2: Proyeksi PCA 2D
    var_ratio = pca.explained_variance_ratio_ * 100
    for c in [0, 1, 2]:
        sub = df[df["cluster"] == c]
        axes[1].scatter(
            sub["PCA1"],
            sub["PCA2"],
            c=CLUSTER_COLORS[c],
            label=f"Kluster {c}",
            alpha=0.68,
            s=32,
            edgecolors="white",
            linewidth=0.4,
        )
    axes[1].scatter(
        centroids_pca[:, 0],
        centroids_pca[:, 1],
        c="black",
        marker="X",
        s=180,
        label="Centroid",
        zorder=6,
    )
    axes[1].set_title(
        f"Visualisasi PCA 2D (Total Varians: {var_ratio.sum():.1f}%)",
        fontweight="bold",
        fontsize=11,
    )
    axes[1].set_xlabel(f"PC 1 ({var_ratio[0]:.1f}%)")
    axes[1].set_ylabel(f"PC 2 ({var_ratio[1]:.1f}%)")
    axes[1].legend(fontsize=8.5, loc="upper left")

    # Panel 3: Grouped Bar Chart Profil Rata-Rata Skor per Kluster
    melted = df.melt(
        id_vars=["cluster"],
        value_vars=["math score", "reading score", "writing score"],
        var_name="Mata Pelajaran",
        value_name="Skor",
    )
    melted["Mata Pelajaran"] = melted["Mata Pelajaran"].str.replace(" score", "").str.title()
    sns.barplot(
        data=melted,
        x="cluster",
        y="Skor",
        hue="Mata Pelajaran",
        palette=["#4E79A7", "#F28E2B", "#59A14F"],
        errorbar=None,
        ax=axes[2],
    )
    for container in axes[2].containers:
        axes[2].bar_label(container, fmt="%.1f", fontsize=8, padding=2)
    axes[2].set_title("Profil Rata-rata Skor Tiap Kluster", fontweight="bold", fontsize=11)
    axes[2].set_xlabel("Segmen Kluster")
    axes[2].set_ylabel("Rata-rata Skor")
    axes[2].set_xticklabels([CLUSTER_SHORT[i] for i in [0, 1, 2]])
    axes[2].set_ylim(0, 102)
    axes[2].legend(title="Bidang", fontsize=8.5, title_fontsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "03_visualisasi_kluster.png"), bbox_inches="tight")
    plt.close()

    # =========================================================================
    # 4. BUSINESS INTERPRETATION & PROFIL DEMOGRAFI
    # =========================================================================
    print("\n" + "=" * 70)
    print("TAHAP 4: BUSINESS INTERPRETATION (PROFIL DEMOGRAFI PER KLASTER)")
    print("=" * 70)

    prep_ct = pd.crosstab(df["cluster"], df["test preparation course"], normalize="index") * 100
    lunch_ct = pd.crosstab(df["cluster"], df["lunch"], normalize="index") * 100
    gender_ct = pd.crosstab(df["cluster"], df["gender"], normalize="index") * 100
    parent_ct = pd.crosstab(df["cluster"], df["parental level of education"], normalize="index") * 100

    print("\nPartisipasi Test Preparation Course (%):")
    print(prep_ct.round(1))
    print("\nTipe Lunch / Subsidi (%):")
    print(lunch_ct.round(1))
    print("\nGender (%):")
    print(gender_ct.round(1))
    print("\nPendidikan Orang Tua (%):")
    print(parent_ct.round(1))

    # Visualisasi Profil Demografi Bisnis
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))

    # Panel 1: Ukuran Segmen (Pie / Bar Horizontal)
    counts = df["cluster"].value_counts().sort_index()
    bars = axes[0].bar(
        [CLUSTER_SHORT[i] for i in counts.index],
        counts.values,
        color=[CLUSTER_COLORS[i] for i in counts.index],
        width=0.55,
    )
    for bar, val in zip(bars, counts.values):
        pct = val / len(df) * 100
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 8,
            f"{val} siswa\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    axes[0].set_title("Proporsi Ukuran Tiap Segmen", fontweight="bold", fontsize=11)
    axes[0].set_ylabel("Jumlah Siswa")
    axes[0].set_ylim(0, max(counts.values) * 1.22)

    # Panel 2: Test Preparation Course per Kluster
    prep_plot = prep_ct[["completed", "none"]].copy()
    prep_plot.index = [CLUSTER_SHORT[i] for i in prep_plot.index]
    prep_plot.plot(
        kind="bar",
        stacked=True,
        color=["#59A14F", "#BAB0AC"],
        ax=axes[1],
        rot=0,
        width=0.55,
    )
    for c_idx, container in enumerate(axes[1].containers):
        axes[1].bar_label(container, fmt="%.1f%%", label_type="center", fontsize=8.5, color="white", fontweight="bold")
    axes[1].set_title("Partisipasi Test Preparation Course", fontweight="bold", fontsize=11, pad=26)
    axes[1].set_ylabel("Persentase (%)")
    axes[1].set_ylim(0, 105)
    axes[1].legend(
        ["Completed", "None"],
        frameon=True,
        fontsize=8.5,
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
    )

    # Panel 3: Tipe Lunch (Indikator Sosio-Ekonomi) per Kluster
    lunch_plot = lunch_ct[["standard", "free/reduced"]].copy()
    lunch_plot.index = [CLUSTER_SHORT[i] for i in lunch_plot.index]
    lunch_plot.plot(
        kind="bar",
        stacked=True,
        color=["#4E79A7", "#F28E2B"],
        ax=axes[2],
        rot=0,
        width=0.55,
    )
    for container in axes[2].containers:
        axes[2].bar_label(container, fmt="%.1f%%", label_type="center", fontsize=8.5, color="white", fontweight="bold")
    axes[2].set_title("Status Lunch (Daya Beli / Subsidi)", fontweight="bold", fontsize=11, pad=26)
    axes[2].set_ylabel("Persentase (%)")
    axes[2].set_ylim(0, 105)
    axes[2].legend(
        ["Standard", "Free/Reduced"],
        frameon=True,
        fontsize=8.5,
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
    )

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "04_profil_demografi_bisnis.png"), bbox_inches="tight")
    plt.close()

    print("\nSemua grafik & file ringkasan berhasil disimpan ke:", OUT_DIR)


if __name__ == "__main__":
    main()
