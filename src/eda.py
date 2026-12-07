import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def classify_airfoil_families(
    active_ids: set[str],
    manifest_csv: str = "data/processed/uiuc_manifest.csv",
    norm_npz: str = "data/processed/uiuc_normalized.npz",
) -> pd.DataFrame:
    """Classify active airfoils into thickness and camber/reflex categories."""
    df_man = pd.read_csv(manifest_csv)
    df_man = df_man[df_man["airfoil_id"].isin(active_ids)].copy().reset_index(drop=True)

    # Detect reflex camber directly from normalized camber line near trailing edge (x >= 0.70)
    data = np.load(norm_npz)
    x = data["x_grid"]
    names = list(data["names"])
    y_uppers = data["y_upper"]
    y_lowers = data["y_lower"]

    name_to_idx = {n: i for i, n in enumerate(names)}
    te_mask = x >= 0.70

    camber_types = []
    for _, row in df_man.iterrows():
        aid = row["airfoil_id"]
        max_c = row["max_camber"]
        if max_c < 0.005:
            camber_types.append("Symmetric (<0.5% c)")
            continue

        idx = name_to_idx[aid]
        camber = 0.5 * (y_uppers[idx] + y_lowers[idx])
        # Reflex: positive mid-chord camber that curves upward (negative or rising slope) near TE
        mid_camber = float(np.mean(camber[(x >= 0.25) & (x <= 0.55)]))
        te_min = float(np.min(camber[te_mask]))
        te_end = float(camber[-1])
        if mid_camber > 0.003 and (te_min < -0.001 or (te_end - te_min > 0.002 and camber[x >= 0.80].mean() < 0.003)):
            camber_types.append("Reflexed")
        else:
            camber_types.append("Cambered")

    df_man["camber_type"] = camber_types
    df_man["thickness_class"] = pd.cut(
        df_man["max_thickness"] * 100.0,
        bins=[0.0, 9.0, 15.0, 40.0],
        labels=["Thin (<9%)", "Medium (9-15%)", "Thick (>15%)"],
    )
    return df_man


def run_physical_sanity_checks(df: pd.DataFrame, df_geo: pd.DataFrame):
    """Print quantitative sanity checks for the Data section and viva prep."""
    print("=" * 65)
    print(f"Day 8 EDA Summary: {len(df):,} clean rows | {df['airfoil_id'].nunique()} unique airfoils")
    print("=" * 65)

    print("\n1. Aerodynamic Target Summary Statistics:")
    cols = ["CL", "CD", "CM", "Top_Xtr", "Bot_Xtr"]
    print(df[cols].describe().T[["mean", "std", "min", "50%", "max"]].round(4).to_string())

    print("\n2. Geometric Diversity Breakdown (365 Active Airfoils):")
    print("   By Thickness:")
    for k, v in df_geo["thickness_class"].value_counts().items():
        print(f"     {str(k):18s}: {v:3d} ({v / len(df_geo) * 100:.1f}%)")
    print("   By Camber / Reflex:")
    for k, v in df_geo["camber_type"].value_counts().items():
        print(f"     {str(k):18s}: {v:3d} ({v / len(df_geo) * 100:.1f}%)")

    print("\n3. Physical Sanity Checks:")
    # Check A: Mean CD should decrease monotonically as Re increases (attached cruise |alpha| <= 4)
    cruise = df[df["alpha"].abs() <= 4.0]
    re_cd = cruise.groupby("Re")["CD"].mean()
    print("   Mean Cruise CD (|alpha| <= 4 deg) vs. Re (should decrease with Re):")
    for re_val, cd_val in re_cd.items():
        print(f"     Re = {re_val:9.0f} -> mean CD = {cd_val:.5f}")

    # Check B: Symmetric airfoils at alpha = 0 deg should have CL ~ 0 and CM ~ 0
    sym_ids = set(df_geo[df_geo["camber_type"] == "Symmetric (<0.5% c)"]["airfoil_id"])
    sym_zero = df[(df["airfoil_id"].isin(sym_ids)) & (df["alpha"] == 0.0)]
    if not sym_zero.empty:
        print(
            f"   Symmetric Airfoils at alpha=0 deg (n={len(sym_zero)}): "
            f"mean CL = {sym_zero['CL'].mean():+.5f}, mean CM = {sym_zero['CM'].mean():+.5f}"
        )


def plot_eda_figures(df: pd.DataFrame, df_geo: pd.DataFrame, cst_csv: str = "data/processed/uiuc_cst_weights.csv"):
    df_cst = pd.read_csv(cst_csv)
    cst_sub = df_cst[df_cst["airfoil_id"].isin(set(df["airfoil_id"].unique()))]

    # --- Figure 1: Aerodynamic Targets (CL, CD, log10(CD), CM, Top_Xtr, Bot_Xtr) ---
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.2))
    specs = [
        (df["CL"], r"$C_L$", "#2563eb", "Lift Coefficient"),
        (df["CD"], r"$C_D$", "#16a34a", "Drag Coefficient (Skewed)"),
        (np.log10(df["CD"]), r"$\log_{10}(C_D)$", "#0f766e", "Log-Drag (Well-Scaled Target)"),
        (df["CM"], r"$C_M$", "#ea580c", "Pitching Moment"),
        (df["Top_Xtr"], r"$x_{tr,\mathrm{top}} / c$", "#7c3aed", "Upper Transition Location"),
        (df["Bot_Xtr"], r"$x_{tr,\mathrm{bot}} / c$", "#db2777", "Lower Transition Location"),
    ]
    for ax, (vals, xlabel, color, title) in zip(axes.flat, specs):
        ax.hist(vals, bins=45, color=color, alpha=0.85, edgecolor="white", linewidth=0.4)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Count")
        ax.grid(True, alpha=0.3)
    fig.suptitle(
        f"Day 8 EDA (1/4): Aerodynamic Target Distributions ({len(df):,} Clean Points)",
        fontweight="bold",
        fontsize=12,
    )
    plt.tight_layout()
    plt.savefig("figures/day8_eda_targets.png", dpi=200)
    plt.close(fig)

    # --- Figure 2: Alpha vs. Re Convergence Coverage Heatmap + Re Bar Chart ---
    pivot = df.pivot_table(index="Re", columns="alpha", values="CL", aggfunc="count", fill_value=0)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.4), gridspec_kw={"width_ratios": [2.4, 1.0]})

    im = axes[0].imshow(pivot.values, aspect="auto", cmap="viridis")
    axes[0].set_yticks(range(len(pivot.index)))
    axes[0].set_yticklabels([f"{r:.1e}" for r in pivot.index])
    step = max(1, len(pivot.columns) // 10)
    axes[0].set_xticks(range(0, len(pivot.columns), step))
    axes[0].set_xticklabels([f"{a:.1f}" for a in pivot.columns[::step]])
    axes[0].set_xlabel(r"Angle of Attack $\alpha$ (deg)")
    axes[0].set_ylabel("Reynolds Number")
    axes[0].set_title(r"Converged Airfoils per ($\alpha$, Re) Cell", fontweight="bold")
    plt.colorbar(im, ax=axes[0], label="Airfoil Count")

    re_counts = df.groupby("Re").size()
    axes[1].bar([f"{r:.1e}" for r in re_counts.index], re_counts.values, color="#2563eb", alpha=0.85, width=0.55)
    axes[1].set_title("Total Points per Reynolds Number", fontweight="bold")
    axes[1].set_xlabel("Re")
    axes[1].set_ylabel("Row Count")
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].grid(True, axis="y", alpha=0.3)

    fig.suptitle("Day 8 EDA (2/4): Reynolds Number & Angle-of-Attack Coverage", fontweight="bold", fontsize=12)
    plt.tight_layout()
    plt.savefig("figures/day8_eda_coverage.png", dpi=200)
    plt.close(fig)

    # --- Figure 3: Geometric Diversity (Thickness vs. Camber + Family Counts) ---
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))
    color_map = {
        "Symmetric (<0.5% c)": "#2563eb",
        "Cambered": "#16a34a",
        "Reflexed": "#ea580c",
    }
    for fam, color in color_map.items():
        sub = df_geo[df_geo["camber_type"] == fam]
        axes[0].scatter(
            sub["max_thickness"] * 100.0,
            sub["max_camber"] * 100.0,
            s=28,
            alpha=0.75,
            color=color,
            label=f"{fam} (n={len(sub)})",
        )
    axes[0].set_xlabel("Max Thickness (% chord)")
    axes[0].set_ylabel("Max Camber (% chord)")
    axes[0].set_title("Thickness vs. Camber Space (365 Active Airfoils)", fontweight="bold")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8.5)

    t_counts = df_geo["thickness_class"].value_counts().reindex(["Thin (<9%)", "Medium (9-15%)", "Thick (>15%)"])
    bars = axes[1].bar(t_counts.index, t_counts.values, color=["#0284c7", "#0d9488", "#4f46e5"], width=0.5)
    for b, v in zip(bars, t_counts.values):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 4, str(int(v)), ha="center", fontweight="bold")
    axes[1].set_ylabel("Airfoil Count")
    axes[1].set_title("Thickness Class Distribution", fontweight="bold")
    axes[1].set_ylim(0, max(t_counts.values) * 1.15)
    axes[1].grid(True, axis="y", alpha=0.3)

    fig.suptitle("Day 8 EDA (3/4): Airfoil Geometric Diversity", fontweight="bold", fontsize=12)
    plt.tight_layout()
    plt.savefig("figures/day8_eda_geometry.png", dpi=200)
    plt.close(fig)

    # --- Figure 4: Kulfan CST Weight Distributions ---
    w_cols = [f"wu_{i}" for i in range(8)] + [f"wl_{i}" for i in range(8)]
    fig, ax = plt.subplots(figsize=(12, 4.4))
    bp = ax.boxplot(
        [cst_sub[c].values for c in w_cols],
        tick_labels=w_cols,
        showfliers=False,
        patch_artist=True,
    )
    for idx, box in enumerate(bp["boxes"]):
        box.set_facecolor("#bfdbfe" if idx < 8 else "#fed7aa")
    ax.axhline(0.0, color="k", lw=0.9, ls="--")
    ax.axvline(8.5, color="#64748b", lw=1.0, ls=":")
    ax.set_ylabel("CST Bernstein Weight Value")
    ax.set_title("Day 8 EDA (4/4): Kulfan CST Weight Distributions (Upper Blue vs. Lower Orange)", fontweight="bold")
    ax.tick_params(axis="x", rotation=30)
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig("figures/day8_eda_cst_weights.png", dpi=200)
    plt.close(fig)

    print("\nSaved all 4 Day 8 EDA figures:")
    print("  - figures/day8_eda_targets.png")
    print("  - figures/day8_eda_coverage.png")
    print("  - figures/day8_eda_geometry.png")
    print("  - figures/day8_eda_cst_weights.png")


def main():
    df = pd.read_parquet("data/processed/xfoil_cleaned.parquet")
    df_geo = classify_airfoil_families(set(df["airfoil_id"].unique()))
    run_physical_sanity_checks(df, df_geo)
    plot_eda_figures(df, df_geo)


if __name__ == "__main__":
    main()