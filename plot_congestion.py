
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Load dataset
root = Path(__file__).resolve().parent
df = pd.read_csv(root / 'iot_ml_dataset.csv')

# Verify congestion labels
assert (df.congestion == (df.bottleneck_drops > 0)).all()

# IEEE figure formatting
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 8,
    'pdf.fonttype': 42
})

fig, ax = plt.subplots(figsize=(3.5, 2.65))

# Plot congested and non-congested windows
for label, marker, color, name in [
    (0, 'o', '#397fbd', 'Non-congested'),
    (1, 'x', '#b33b32', 'Congested')
]:
    d = df[df.congestion == label]

    ax.scatter(
        d.offered_load_mbps,
        d.delay_ms,
        s=9 if label == 0 else 13,
        marker=marker,
        c=color,
        alpha=0.65,
        linewidths=0.65,
        label=name
    )

# Bottleneck capacity
ax.axvline(
    5,
    color='0.3',
    linestyle='--',
    linewidth=0.8,
    label='5 Mbps bottleneck'
)

# Axis labels and formatting
ax.set(
    xlabel='Offered load (Mbps)',
    ylabel='Mean delay (ms)'
)

ax.set_ylim(bottom=0)

ax.grid(alpha=0.15, linewidth=0.5)

ax.legend(
    loc='upper left',
    fontsize=6.5,
    frameon=True,
    markerscale=1.1
)

fig.tight_layout(pad=0.6)

# Save figures
fig.savefig(root / 'congestion_scatter.pdf')
fig.savefig(root / 'congestion_scatter.png', dpi=300)

plt.close(fig)

print("Figures generated successfully.")
print("Measurement windows:", len(df))
print("Congested windows:", df.congestion.sum())
print("Maximum delay (ms):", df.delay_ms.max())

