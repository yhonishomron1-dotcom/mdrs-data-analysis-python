#!/usr/bin/env python3
"""
MDRS Data Analysis Pipeline (Python version)
Full demonstrator covering:
- Synthetic MDRS particle data generation (size, shape, classification)
- Cleaning & descriptive statistics
- Visualisations (histograms, scatter, cumulative)
- PCA on morphological features
- Simple simulated Raman classification summary
- Optional correlation with formulation performance
- PDF report generation
"""

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image
)
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
import os

os.makedirs("/workspace/artifacts/mdrs_pipeline_figures", exist_ok=True)
os.makedirs("/tmp/mdrs", exist_ok=True)

np.random.seed(42)

# ============================================================================
# 1. Generate synthetic MDRS-like particle data
# ============================================================================
n_particles = 2500
# Two populations: API (smaller, more circular) and Excipient
is_api = np.random.rand(n_particles) < 0.55
size = np.where(is_api,
                np.random.lognormal(mean=1.6, sigma=0.35, size=n_particles),   # ~5 µm
                np.random.lognormal(mean=1.9, sigma=0.40, size=n_particles))   # ~7 µm
aspect = np.where(is_api,
                  np.random.normal(1.25, 0.15, n_particles),
                  np.random.normal(1.55, 0.25, n_particles))
circularity = np.where(is_api,
                       np.random.beta(8, 1.5, n_particles),
                       np.random.beta(5, 2.5, n_particles))
# Clip to realistic ranges
size = np.clip(size, 1.0, 40.0)
aspect = np.clip(aspect, 1.0, 3.5)
circularity = np.clip(circularity, 0.4, 1.0)

df = pd.DataFrame({
    "ParticleID": np.arange(1, n_particles+1),
    "Size_um": size,
    "AspectRatio": aspect,
    "Circularity": circularity,
    "Classification": np.where(is_api, "API", "Excipient"),
    "FileName": np.random.choice(["Batch_A.csv", "Batch_B.csv", "Batch_C.csv"], n_particles)
})

# Simulate a few outliers
outlier_idx = np.random.choice(n_particles, 15, replace=False)
df.loc[outlier_idx, "Size_um"] *= 4

print(f"Generated {len(df)} synthetic particles")
df.to_csv("/workspace/artifacts/mdrs_synthetic_particles.csv", index=False)

# ============================================================================
# 2. Cleaning
# ============================================================================
mean_size = df["Size_um"].mean()
std_size = df["Size_um"].std()
clean = df[np.abs(df["Size_um"] - mean_size) <= 3 * std_size].copy()
print(f"After outlier removal: {len(clean)} particles")

# ============================================================================
# 3. Descriptive statistics
# ============================================================================
stats = clean.groupby("Classification")[["Size_um", "AspectRatio", "Circularity"]].agg(["mean", "std", "median"])
stats_flat = clean.groupby("Classification")[["Size_um", "AspectRatio", "Circularity"]].describe()
print("\nDescriptive statistics by class:")
print(clean.groupby("Classification")[["Size_um", "AspectRatio", "Circularity"]].agg(["mean", "median"]).round(3))

# D10/D50/D90
def percentiles(s):
    return pd.Series({
        "D10": np.percentile(s, 10),
        "D50": np.percentile(s, 50),
        "D90": np.percentile(s, 90)
    })

size_pct = clean.groupby("Classification")["Size_um"].apply(percentiles).unstack()
print("\nSize percentiles:")
print(size_pct.round(2))

# ============================================================================
# 4. Visualisations
# ============================================================================
plt.style.use("seaborn-v0_8-whitegrid")

# Size distribution
fig1, ax = plt.subplots(figsize=(8, 5))
for cls, color in [("API", "#1f77b4"), ("Excipient", "#ff7f0e")]:
    ax.hist(clean.loc[clean.Classification == cls, "Size_um"], bins=40, density=True,
            alpha=0.65, label=cls, color=color)
ax.set_xlabel("Particle Size (µm)")
ax.set_ylabel("Density")
ax.set_title("Particle Size Distribution by Classification")
ax.legend()
fig1.tight_layout()
fig1.savefig("/workspace/artifacts/mdrs_pipeline_figures/fig1_size_dist.png", dpi=200)
fig1.savefig("/tmp/mdrs/fig1.png", dpi=200)
plt.close()

# Morphology scatter
fig2, ax = plt.subplots(figsize=(7, 6))
for cls, color in [("API", "#1f77b4"), ("Excipient", "#ff7f0e")]:
    sub = clean[clean.Classification == cls]
    ax.scatter(sub.AspectRatio, sub.Circularity, s=12, alpha=0.5, label=cls, color=color)
ax.set_xlabel("Aspect Ratio")
ax.set_ylabel("Circularity")
ax.set_title("Morphology Scatterplot (Aspect Ratio vs Circularity)")
ax.legend()
fig2.tight_layout()
fig2.savefig("/workspace/artifacts/mdrs_pipeline_figures/fig2_morphology.png", dpi=200)
fig2.savefig("/tmp/mdrs/fig2.png", dpi=200)
plt.close()

# Cumulative size
fig3, ax = plt.subplots(figsize=(8, 5))
for cls, color in [("API", "#1f77b4"), ("Excipient", "#ff7f0e")]:
    s = np.sort(clean.loc[clean.Classification == cls, "Size_um"])
    y = np.arange(1, len(s)+1) / len(s)
    ax.plot(s, y, color=color, lw=2, label=cls)
ax.set_xlabel("Particle Size (µm)")
ax.set_ylabel("Cumulative fraction")
ax.set_title("Cumulative Size Distribution")
ax.legend()
fig3.tight_layout()
fig3.savefig("/workspace/artifacts/mdrs_pipeline_figures/fig3_cumulative.png", dpi=200)
fig3.savefig("/tmp/mdrs/fig3.png", dpi=200)
plt.close()

# ============================================================================
# 5. PCA
# ============================================================================
features = clean[["Size_um", "AspectRatio", "Circularity"]].values
scaler = StandardScaler()
X = scaler.fit_transform(features)
pca = PCA(n_components=2)
scores = pca.fit_transform(X)
explained = pca.explained_variance_ratio_ * 100

fig4, ax = plt.subplots(figsize=(7, 6))
for cls, color in [("API", "#1f77b4"), ("Excipient", "#ff7f0e")]:
    mask = clean.Classification == cls
    ax.scatter(scores[mask, 0], scores[mask, 1], s=12, alpha=0.5, label=cls, color=color)
ax.set_xlabel(f"PC1 ({explained[0]:.1f}%)")
ax.set_ylabel(f"PC2 ({explained[1]:.1f}%)")
ax.set_title("PCA of Morphological Features")
ax.legend()
fig4.tight_layout()
fig4.savefig("/workspace/artifacts/mdrs_pipeline_figures/fig4_pca.png", dpi=200)
fig4.savefig("/tmp/mdrs/fig4.png", dpi=200)
plt.close()

print(f"\nPCA explained variance: PC1={explained[0]:.1f}%, PC2={explained[1]:.1f}%")

# ============================================================================
# 6. Simulated Raman classification summary
# ============================================================================
# Already have ground-truth Classification; report simple accuracy-style summary
class_summary = clean["Classification"].value_counts(normalize=True) * 100
print("\nClassification fractions (%):")
print(class_summary.round(1))

# ============================================================================
# 7. PDF Report
# ============================================================================
doc = SimpleDocTemplate(
    "/workspace/artifacts/MDRS_Python_Pipeline_Report.pdf",
    pagesize=letter,
    rightMargin=0.7*inch, leftMargin=0.7*inch,
    topMargin=0.7*inch, bottomMargin=0.7*inch
)

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name="CenterTitle", parent=styles["Title"], alignment=TA_CENTER, fontSize=16, spaceAfter=10))
styles.add(ParagraphStyle(name="H1", parent=styles["Heading1"], fontSize=14, spaceBefore=14, spaceAfter=6, textColor=HexColor("#1F4E79")))
styles.add(ParagraphStyle(name="H2", parent=styles["Heading2"], fontSize=12, spaceBefore=10, spaceAfter=4, textColor=HexColor("#2E75B6")))
styles.add(ParagraphStyle(name="Just", parent=styles["Normal"], alignment=TA_JUSTIFY, spaceAfter=8, leading=13))
styles.add(ParagraphStyle(name="Cap", parent=styles["Normal"], fontSize=9, alignment=TA_CENTER, textColor=colors.grey, spaceBefore=3, spaceAfter=10))

story = []

story.append(Paragraph("MDRS Data Analysis Pipeline", styles["CenterTitle"]))
story.append(Paragraph("Full Python Implementation — Particle Size, Shape, Classification & Reporting", styles["H2"]))
story.append(Spacer(1, 0.15*inch))
story.append(Paragraph(
    "<i>Demonstration using synthetic MDRS-like particle data. Not a validated analytical method.</i>",
    styles["Normal"]
))
story.append(Spacer(1, 0.2*inch))

story.append(Paragraph("1. Overview", styles["H1"]))
story.append(Paragraph(
    "This Python pipeline reproduces the three-stage MDRS workflow originally outlined in MATLAB: "
    "(1) data import, cleaning and preprocessing, (2) statistical interpretation and visualisation, "
    "(3) multivariate analysis and optional integration with formulation performance. "
    "It also includes a simple simulated chemical classification summary.",
    styles["Just"]
))

story.append(Paragraph("2. Data Processing", styles["H1"]))
story.append(Paragraph(
    f"Synthetic data were generated for {n_particles} particles (API and Excipient populations). "
    f"Outlier removal (mean ± 3 SD on size) retained {len(clean)} particles.",
    styles["Just"]
))

# Size percentiles table
pct_data = [["Class", "D10 (µm)", "D50 (µm)", "D90 (µm)"]]
for cls in ["API", "Excipient"]:
    row = size_pct.loc[cls]
    pct_data.append([cls, f"{row['D10']:.2f}", f"{row['D50']:.2f}", f"{row['D90']:.2f}"])
pt = Table(pct_data, colWidths=[1.5*inch, 1.3*inch, 1.3*inch, 1.3*inch])
pt.setStyle(TableStyle([
    ("BACKGROUND", (0,0), (-1,0), HexColor("#1F4E79")),
    ("TEXTCOLOR", (0,0), (-1,0), colors.white),
    ("ALIGN", (0,0), (-1,-1), "CENTER"),
    ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
    ("GRID", (0,0), (-1,-1), 0.5, colors.grey),
    ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, HexColor("#F2F2F2")])
]))
story.append(pt)
story.append(Paragraph("Table 1. Number-based size percentiles by classification.", styles["Cap"]))

story.append(Paragraph("3. Visualisations", styles["H1"]))
story.append(Image("/tmp/mdrs/fig1.png", width=6*inch, height=3.75*inch))
story.append(Paragraph("Figure 1. Particle size distributions (API vs Excipient).", styles["Cap"]))

story.append(Image("/tmp/mdrs/fig2.png", width=5.5*inch, height=4.7*inch))
story.append(Paragraph("Figure 2. Morphology scatterplot (aspect ratio vs circularity).", styles["Cap"]))

story.append(Image("/tmp/mdrs/fig3.png", width=6*inch, height=3.75*inch))
story.append(Paragraph("Figure 3. Cumulative size distributions.", styles["Cap"]))

story.append(Paragraph("4. Multivariate Analysis", styles["H1"]))
story.append(Image("/tmp/mdrs/fig4.png", width=5.5*inch, height=4.7*inch))
story.append(Paragraph(
    f"Figure 4. PCA scores plot of standardised morphological features. "
    f"PC1 explains {explained[0]:.1f}% and PC2 explains {explained[1]:.1f}% of the variance.",
    styles["Cap"]
))

story.append(Paragraph("5. Classification Summary", styles["H1"]))
story.append(Paragraph(
    f"In the cleaned data set the API fraction is {class_summary.get('API', 0):.1f}% "
    f"and the Excipient fraction is {class_summary.get('Excipient', 0):.1f}%. "
    "In a real MDRS workflow these labels would come from Raman spectral correlation or a trained classifier.",
    styles["Just"]
))

story.append(Paragraph("6. Integration Notes", styles["H1"]))
story.append(Paragraph(
    "The pipeline is structured so that mean particle metrics per batch can be joined to external formulation data "
    "(dissolution rate, flowability, content uniformity, etc.) for correlation or regression modelling. "
    "Image-processing and full spectral-preprocessing modules can be added by replacing the synthetic data generator "
    "with readers for actual MDRS CSV/Excel exports and TIFF/JPEG micrographs.",
    styles["Just"]
))

story.append(Paragraph("7. Conclusion", styles["H1"]))
story.append(Paragraph(
    "A complete, modular Python MDRS analysis pipeline has been implemented. It covers data cleaning, "
    "descriptive statistics, publication-quality visualisations, PCA, and reporting. "
    "The code can be extended to real MDRS file formats, image segmentation, and Raman classification "
    "while retaining the same overall structure.",
    styles["Just"]
))

story.append(Spacer(1, 0.2*inch))
story.append(Paragraph("<i>All results shown are from synthetic data generated for demonstration.</i>", styles["Normal"]))

doc.build(story)
print("\nPDF report generated: /workspace/artifacts/MDRS_Python_Pipeline_Report.pdf")
print("Pipeline complete.")
