import os
import matplotlib.pyplot as plt

sentences = [129290, 322851, 483998]           # training sentences in each size
sizes = ["1M words", "2.5M words", "Full"]

# CER from restore.py, all at 250k steps
all_gaps = {"Baseline": [0.560, 0.552, 0.557], "Sandhi 40%": [0.581, 0.587, 0.577]}
junction = {"Baseline": [0.700, 0.696, 0.711], "Sandhi 40%": [0.671, 0.688, 0.664]}
colors = {"Baseline": "#2a78d6", "Sandhi 40%": "#eb6834"}

fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
for ax, title, data in [(axes[0], "All gaps", all_gaps), (axes[1], "Junction gaps", junction)]:
    for name, cer in data.items():
        ax.plot(sentences, cer, marker="o", linewidth=2, color=colors[name], label=name)
        for x, y in zip(sentences, cer):       # write the number next to each dot
            top = y == max(d[sentences.index(x)] for d in data.values())
            ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points",
                        xytext=(0, 8 if top else -16), ha="center", fontsize=9)
    ax.set_title(title)
    ax.set_xticks(sentences, sizes)
    ax.set_xlim(80000, 530000)
    ax.set_ylim(0.50, 0.75)
    ax.set_xlabel("Training data")
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)

axes[0].set_ylabel("CER (lower is better)")
axes[0].legend(frameon=False, loc="upper left")
fig.suptitle("More data did not clearly lower CER (250k steps, one run each)")
fig.tight_layout()
os.makedirs("plots", exist_ok=True)
fig.savefig("plots/cer_vs_data_size.png", dpi=200)
print("saved plots/cer_vs_data_size.png")