"""Plot the twin's return manifold beside the recording around one fill (#40 acceptance: F042).

    python -m fridge_twin.greybox.manifold_plot                     # F042: cold fill during a magnet fill
    python -m fridge_twin.greybox.manifold_plot --fill F027 --margin 60

Replays the fill's episode through the twin with the operator's actions (as `replay` does) and writes
<out>/replay/<fill>_manifold.png: Return Manifold psi and Main Return #1 psi (recording vs twin, with the PSV400HE
relief), the flows into the manifold (MagRet bypass as recorded and as the manifold takes it, with the flow above
the meter's full scale estimated; Separator Return as the twin sees it; Main Return recorded vs twin), and the
valves with the MagRet bypass opening. Training episodes (L06 + L07) only.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from ..env.config import EnvConfig  # noqa: E402
from ..env.episodes import DatasetEpisodes  # noqa: E402
from .__main__ import REPO, replay_episode  # noqa: E402
from .backend import GreyBoxBackend  # noqa: E402
from .params import DEFAULT_PATH, load_params  # noqa: E402

REC, TWIN, C3, C4 = "#257de0", "#f47230", "#00b894", "#f2a600"   # categorical slots 1-4 (dataviz palette)
SHADE = "#9c9c9c"


def plot_fill(trace: pd.DataFrame, frame: pd.DataFrame, fill_id: str, margin_min: int, relief_psi: float,
              path: Path) -> dict:
    """Write the figure; return the manifold peaks (recorded and twin psi) in the window and during the fill."""
    fill = frame.index[frame["lbl__fill_id"] == fill_id]
    t0, t1 = fill.min() - pd.Timedelta(minutes=margin_min), fill.max() + pd.Timedelta(minutes=margin_min)
    w = trace.loc[t0:t1]
    f = frame.loc[w.index]
    x = w.index.tz_localize(None) if w.index.tz is not None else w.index

    fig, ax = plt.subplots(4, 1, figsize=(11, 10), sharex=True, gridspec_kw={"height_ratios": [3, 2, 3, 2]})

    def shade(a):
        a.axvspan(fill.min().tz_localize(None), fill.max().tz_localize(None), color=SHADE, alpha=0.15, lw=0)
        mf = f["ctx__magnet_fill"].fillna(False).astype(bool).to_numpy()
        if mf.any():
            a.fill_between(x, 0, 1, where=mf, transform=a.get_xaxis_transform(), color=C3, alpha=0.08, lw=0)
        a.grid(True, color="#e6e6e6", lw=0.6)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)

    a = ax[0]
    a.plot(x, w["rec__obs__return_manifold_psi"], color=REC, lw=2, label="recorded")
    a.plot(x, w["twin__obs__return_manifold_psi"], color=TWIN, lw=2, label="twin")
    a.axhline(relief_psi, color="#666666", lw=1, ls="--")
    a.text(x[0], relief_psi, " PSV400HE relief 3 psi", va="bottom", fontsize=8, color="#444444")
    a.set_ylabel("Return Manifold (psi)")
    a.legend(loc="upper right", frameon=False)
    inside = w.loc[fill.min():fill.max()]
    peaks = {"rec_peak_psi": float(w["rec__obs__return_manifold_psi"].max()),
             "twin_peak_psi": float(w["twin__obs__return_manifold_psi"].max()),
             "rec_fill_peak_psi": float(inside["rec__obs__return_manifold_psi"].max()),
             "twin_fill_peak_psi": float(inside["twin__obs__return_manifold_psi"].max())}
    a.text(0.99, 0.62, f"peak in the window: recorded {peaks['rec_peak_psi']:.2f}, twin {peaks['twin_peak_psi']:.2f} "
           f"psi\npeak during the fill: recorded {peaks['rec_fill_peak_psi']:.2f}, twin "
           f"{peaks['twin_fill_peak_psi']:.2f} psi", transform=a.transAxes, ha="right", va="top", fontsize=8,
           color="#444444")
    a.set_title(f"{fill_id} (episode {trace.attrs.get('episode', '')}): return manifold, recording vs grey-box "
                f"twin. Grey: the fill; green tint: magnet fill", fontsize=10, loc="left")

    a = ax[1]
    a.plot(x, w["rec__obs__main_return_1_psi"], color=REC, lw=2, label="recorded")
    a.plot(x, w["twin__obs__main_return_1_psi"], color=TWIN, lw=2, label="twin")
    a.set_ylabel("Main Return #1 (psi)")
    a.legend(loc="upper right", frameon=False)

    a = ax[2]
    a.plot(x, w["twin__obs__magret_bypass_return_slm"], color=C3, lw=2, label="MagRet bypass (replayed; pins at 443.74)")
    if "x__magret_bypass_in_slm" in w:
        a.plot(x, w["x__magret_bypass_in_slm"], color=C3, lw=1.5, ls="--",
               label="MagRet bypass into the manifold (estimated where pinned)")
    a.plot(x, w["twin__obs__separator_return_slm"], color=C4, lw=2, label="Separator Return (twin)")
    a.plot(x, w["rec__obs__main_return_slm"], color=REC, lw=1.5, label="Main Return recorded")
    a.plot(x, w["twin__obs__main_return_slm"], color=TWIN, lw=1.5, label="Main Return twin")
    a.set_ylabel("flow into manifold (slm)")
    a.legend(loc="upper right", frameon=False, fontsize=8)

    a = ax[3]
    a.plot(x, w["rec__act__rv_pos_turns"], color=REC, lw=2, label="run valve (turns)")
    a.plot(x, w["rec__act__bv_pos_turns"], color=TWIN, lw=2, ls="--", label="bypass valve (turns)")
    a.set_ylabel("valve (turns)")
    a.plot(x, f["ctx__magret_pct"] / 100.0 * 3.0, color=C3, lw=1.5, label="MagRet bypass opening (0-100 % as 0-3)")
    a.legend(loc="upper right", frameon=False, fontsize=8)
    a.set_xlabel("time (US Central)")
    for a in ax:
        shade(a)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return peaks


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    ap = argparse.ArgumentParser(prog="python -m fridge_twin.greybox.manifold_plot", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fill", default="F042")
    ap.add_argument("--margin", type=int, default=45, help="minutes shown before and after the fill")
    ap.add_argument("--dataset", default=str(REPO / "outputs" / "dataset"))
    ap.add_argument("--params", default=str(DEFAULT_PATH))
    ap.add_argument("--constants", default=str(REPO / "outputs" / "actuators" / "constants.csv"))
    ap.add_argument("--out", default=str(REPO / "outputs" / "greybox"))
    args = ap.parse_args(argv)
    eps = DatasetEpisodes(Path(args.dataset), splits=("train",))
    frame = pd.read_parquet(Path(args.dataset) / "train.parquet")
    rows = frame[frame["lbl__fill_id"] == args.fill]
    if rows.empty:
        ap.error(f"{args.fill} is not a training fill (only L06 + L07 are plotted here)")
    eid = str(rows["lbl__episode_id"].iloc[0])
    params = load_params(Path(args.params))
    constants = Path(args.constants)
    cfg = EnvConfig.from_constants(constants) if constants.exists() else EnvConfig()
    ep = eps.get(eid)
    trace = replay_episode(ep, GreyBoxBackend(params=params), cfg)
    trace.attrs["episode"] = eid
    path = Path(args.out) / "replay" / f"{args.fill}_manifold.png"
    peaks = plot_fill(trace, ep.frame, args.fill, args.margin, params.relief_psi, path)
    print(f"{args.fill} ({eid}): manifold peak during the fill recorded {peaks['rec_fill_peak_psi']:.2f} psi, "
          f"twin {peaks['twin_fill_peak_psi']:.2f} psi (window {peaks['rec_peak_psi']:.2f} vs "
          f"{peaks['twin_peak_psi']:.2f}); wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
