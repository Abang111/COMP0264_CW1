import pandas as pd
import matplotlib.pyplot as plt
import os

# 读取你的结果文件
csv_path = "results.csv"  # 你上传的路径
df = pd.read_csv(csv_path)

# 创建输出文件夹
out_dir = "./Q1_records/plots"
os.makedirs(out_dir, exist_ok=True)

# -------------------------
# 1️⃣ Latency Plot
# -------------------------
plt.figure(figsize=(8,5))
plt.bar(df["question"], df["latency_s"])
plt.xticks(rotation=30, ha="right")
plt.ylabel("Latency (seconds)")
plt.title("Q1 Baseline Inference Latency per Question")
plt.tight_layout()
latency_path = os.path.join(out_dir, "latency_plot.png")
plt.savefig(latency_path, dpi=300)
plt.close()

# -------------------------
# 2️⃣ VRAM Plot
# -------------------------
plt.figure(figsize=(8,5))
plt.bar(df["question"], df["peak_vram_mb"])
plt.xticks(rotation=30, ha="right")
plt.ylabel("Peak VRAM (MB)")
plt.title("Q1 Baseline Peak VRAM per Question")
plt.tight_layout()
vram_path = os.path.join(out_dir, "vram_plot.png")
plt.savefig(vram_path, dpi=300)
plt.close()

print("Plots saved:")
print(latency_path)
print(vram_path)