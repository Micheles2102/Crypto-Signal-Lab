from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


OUT = Path(__file__).resolve().parents[1] / "output" / "figures"
OUT.mkdir(parents=True, exist_ok=True)


def signal(t):
    """Sinusoide didattica con periodo di 8 ore."""
    return np.sin(2 * np.pi * t / 8)


def draw(step_hours: int, filename: str, title: str, subtitle: str, failed: bool) -> None:
    t = np.linspace(0, 24, 1201)
    ts = np.arange(0, 24.0001, step_hours)
    ys = signal(ts)

    fig, ax = plt.subplots(figsize=(13, 6.7), dpi=170)
    fig.patch.set_facecolor("#f7fafb")
    ax.set_facecolor("#ffffff")

    ax.plot(t, signal(t), color="#2563eb", linewidth=3.2, label="Segnale reale: periodo 8 ore", zorder=2)
    markerline, stemlines, baseline = ax.stem(ts, ys, linefmt="#e56a17", markerfmt="o", basefmt=" ")
    plt.setp(stemlines, linewidth=2.0, color="#e56a17", alpha=0.8)
    plt.setp(markerline, markersize=9, markerfacecolor="#e56a17", markeredgecolor="white", markeredgewidth=1.5)

    ax.axhline(0, color="#526b73", linewidth=1.2, zorder=1)
    ax.set_xlim(-0.4, 24.4)
    ax.set_ylim(-1.42, 1.42)
    ax.set_xticks(np.arange(0, 25, 2))
    ax.set_yticks([-1, -0.5, 0, 0.5, 1])
    ax.grid(True, color="#dce5e8", linewidth=0.8, alpha=0.9)
    ax.set_xlabel("Tempo (ore)", fontsize=13, fontweight="bold", color="#102a33")
    ax.set_ylabel("Ampiezza", fontsize=13, fontweight="bold", color="#102a33")
    ax.tick_params(labelsize=11, colors="#334e57")

    fig.suptitle(title, fontsize=21, fontweight="bold", color="#102a33", y=0.98)
    ax.set_title(subtitle, fontsize=13, color="#526b73", pad=13)

    handles = [
        plt.Line2D([0], [0], color="#2563eb", lw=3.2, label="Segnale reale (linea blu)"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="#e56a17",
                   markeredgecolor="white", markersize=10, label="Campioni osservati (punti arancioni)"),
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=11, frameon=True,
              facecolor="white", edgecolor="#c8d8dc")

    if failed:
        ax.annotate(
            "Tutti i campioni valgono 0\nIl segnale osservato sembra costante",
            xy=(12, 0), xytext=(12, -1.12), ha="center", va="center",
            fontsize=13, fontweight="bold", color="#b42318",
            arrowprops=dict(arrowstyle="->", color="#b42318", lw=2),
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#fde8e7", edgecolor="#b42318"),
        )
    else:
        ax.annotate(
            "I punti seguono salita, massimo, discesa e minimo",
            xy=(10, 1), xytext=(15.7, 1.2), ha="center", va="center",
            fontsize=12, fontweight="bold", color="#087f73",
            arrowprops=dict(arrowstyle="->", color="#087f73", lw=2),
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#ddf8f3", edgecolor="#0f9f91"),
        )

    for spine in ax.spines.values():
        spine.set_color("#9fb4ba")

    fig.tight_layout(rect=(0.02, 0.02, 0.98, 0.92))
    fig.savefig(OUT / filename, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


draw(
    1,
    "campionamento_riuscito.png",
    "1. CAMPIONAMENTO RIUSCITO",
    "Un campione ogni ora: 8 campioni per ciascun ciclo di 8 ore",
    failed=False,
)

draw(
    4,
    "campionamento_non_riuscito.png",
    "2. CAMPIONAMENTO NON RIUSCITO",
    "Un campione ogni 4 ore: i campioni cadono sempre sugli attraversamenti dello zero",
    failed=True,
)

print(OUT / "campionamento_riuscito.png")
print(OUT / "campionamento_non_riuscito.png")
