"""
F1 25 telemetry analyzer
========================
Turns a CSV from f1_logger.py into the engineer overlay:
speed / delta / throttle / brake / RPM / gear vs lap distance,
comparing any two laps (default: your two fastest).

Usage:
    python -m workspace.f1_analyze f1_session_20260714_193000.csv
    python -m workspace.f1_analyze f1_session_xxx.csv --laps 3 5

The web UI imports load / lap_summary / build_figure / render_png from here.
"""

import io
import sys
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

RENDER_DPI = 130          # for the inline web chart
DEFAULT_COLORS = ("#3671C6", "#FF8000")   # lap1 (blue), lap2 (orange)

# Corner positions as a fraction of lap distance (turn -> frac), per circuit.
CORNER_FRAC = {1: 0.0731, 2: 0.0998, 3: 0.1459, 4: 0.3267, 5: 0.3728, 6: 0.469,
               7: 0.5035, 8: 0.5495, 9: 0.5686, 10: 0.6261, 11: 0.6872,
               12: 0.7449, 13: 0.787, 14: 0.8451, 15: 0.9307}   # Interlagos
YAS_FRAC = {1: 0.0833, 2: 0.125, 3: 0.1667, 4: 0.2083, 5: 0.2792, 6: 0.5083, 7: 0.525, 8: 0.5625, 9: 0.7167, 10: 0.775, 11: 0.8, 12: 0.8333, 13: 0.8542, 14: 0.875, 15: 0.9375, 16: 0.9833}   # Yas Marina
BARCA_FRAC = {1: 0.172, 2: 0.18, 3: 0.188, 4: 0.377, 5: 0.46, 6: 0.538,
              7: 0.547, 8: 0.558, 9: 0.636, 10: 0.752, 11: 0.808, 12: 0.82,
              13: 0.883, 14: 0.941}   # Barcelona, calibrated to braking zones from telemetry
MELB_FRAC = {1: 0.0708, 2: 0.0958, 3: 0.2125, 4: 0.2375, 5: 0.2792, 6: 0.3583, 7: 0.375, 8: 0.425, 9: 0.6292, 10: 0.6542, 11: 0.7833, 12: 0.8333, 13: 0.8833, 14: 0.9125}   # Albert Park (calibrated: apexes on curvature peaks)
SHANGHAI_FRAC = {1: 0.1102, 2: 0.1216, 3: 0.1446, 4: 0.1634, 5: 0.2229,
                 6: 0.2933, 7: 0.3472, 8: 0.435, 9: 0.473, 10: 0.507,
                 11: 0.572, 12: 0.597, 13: 0.645, 14: 0.8855, 15: 0.904,
                 16: 0.9517}   # Shanghai (calibrated from telemetry braking zones)
SUZUKA_FRAC = {1: 0.1231, 2: 0.1462, 3: 0.1923, 4: 0.2115, 5: 0.2423,
               6: 0.2692, 7: 0.3038, 8: 0.3962, 9: 0.42, 10: 0.4808,
               11: 0.5077, 12: 0.5692, 13: 0.6615, 14: 0.6885, 15: 0.8615,
               16: 0.9325, 17: 0.9423, 18: 0.9577}   # Suzuka (telemetry-nudged)
BAHRAIN_FRAC = {1: 0.1417, 2: 0.1625, 3: 0.1833, 4: 0.2917, 5: 0.3583, 6: 0.3667, 7: 0.3917, 8: 0.425, 9: 0.4917, 10: 0.5125, 11: 0.6458, 12: 0.7167, 13: 0.7708, 14: 0.9083, 15: 0.9333}   # Bahrain (rough; recalibrate)
SAUDI_FRAC = {1: 0.0833, 2: 0.0917, 3: 0.1208, 4: 0.1708, 5: 0.1875, 6: 0.2167, 7: 0.2292, 8: 0.233, 9: 0.2667, 10: 0.2833, 11: 0.2917, 12: 0.3167, 13: 0.398, 14: 0.4458, 15: 0.4917, 16: 0.5042, 17: 0.525, 18: 0.5458, 19: 0.5875, 20: 0.6208, 21: 0.6625, 22: 0.7042, 23: 0.7208, 24: 0.7375, 25: 0.7875, 26: 0.8542, 27: 0.9083}   # Jeddah (rough; recalibrate from laps)
MIAMI_FRAC = {1: 0.0833, 2: 0.1, 3: 0.1208, 4: 0.225, 5: 0.25, 6: 0.275,
              7: 0.3167, 8: 0.3333, 9: 0.4125, 10: 0.4833, 11: 0.5875, 12: 0.6125,
              13: 0.6417, 14: 0.6542, 15: 0.6667, 16: 0.6792, 17: 0.9167,
              18: 0.9417, 19: 0.9792}   # Miami (rough; recalibrate from laps)
IMOLA_FRAC = {1: 0.0583, 2: 0.1833, 3: 0.1958, 4: 0.225, 5: 0.3125, 6: 0.3292,
              7: 0.3875, 8: 0.475, 9: 0.5208, 10: 0.5625, 11: 0.6042, 12: 0.625,
              13: 0.6375, 14: 0.7208, 15: 0.7333, 16: 0.8458, 17: 0.8833,
              18: 0.9167, 19: 0.9875}   # Imola (rough; recalibrate from laps)
MADRING_FRAC = {1: 0.0875, 2: 0.1, 3: 0.1208, 4: 0.2208, 5: 0.2833, 6: 0.2917,
                7: 0.325, 8: 0.3583, 9: 0.3708, 10: 0.4208, 11: 0.45, 12: 0.4958,
                13: 0.5958, 14: 0.65, 15: 0.6958, 16: 0.7292, 17: 0.7417, 18: 0.7875,
                19: 0.8208, 20: 0.8875, 21: 0.9167,
                22: 0.9708}   # Madring (rough; recalibrate from laps)
MONACO_FRAC = {1: 0.0793, 2: 0.2005, 3: 0.2506, 4: 0.2881, 5: 0.359, 6: 0.4332,
               7: 0.4374, 8: 0.4456, 9: 0.5291, 10: 0.6377, 11: 0.6502, 12: 0.7252,
               13: 0.7794, 14: 0.7877, 15: 0.8253, 16: 0.8293, 17: 0.8626,
               18: 0.8917, 19: 0.9166}   # Monaco (bacinger/f1-circuits GPS; recalibrate from laps)
AUSTRIA_FRAC = {1: 0.0773, 2: 0.2274, 3: 0.291, 4: 0.4817, 5: 0.5226, 6: 0.6044,
                7: 0.6726, 8: 0.718, 9: 0.8454,
                10: 0.8954}   # Red Bull Ring (bacinger/f1-circuits GPS; recalibrate from laps)
SILVERSTONE_FRAC = {1: 0.0834, 2: 0.1168, 3: 0.1502, 4: 0.1874, 5: 0.2289,
                    6: 0.3416, 7: 0.3831, 8: 0.4414, 9: 0.5291, 10: 0.6208,
                    11: 0.6417, 12: 0.6667, 13: 0.6917, 14: 0.7209, 15: 0.8711,
                    16: 0.9502, 17: 0.9625,
                    18: 0.9917}   # Silverstone (bacinger/f1-circuits GPS; recalibrate from laps)
SPA_FRAC = {1: 0.062, 2: 0.1582, 3: 0.1707, 4: 0.1915, 5: 0.3505,
            6: 0.3669, 7: 0.3877, 8: 0.4419, 9: 0.4668, 10: 0.5419,
            11: 0.5878, 12: 0.6546, 13: 0.6795, 14: 0.7129, 15: 0.7462,
            16: 0.8423, 17: 0.8842, 18: 0.9678,
            19: 0.9755}   # Spa-Francorchamps (bacinger/f1-circuits GPS; recalibrate from laps)
HUNGARY_FRAC = {1: 0.1378, 2: 0.2544, 3: 0.3001, 4: 0.4045, 5: 0.4628,
                6: 0.5296, 7: 0.5542, 8: 0.5876, 9: 0.625, 10: 0.6709,
                11: 0.7126, 12: 0.7878, 13: 0.8667,
                14: 0.9374}   # Hungaroring (bacinger/f1-circuits GPS; recalibrate from laps)
ZANDVOORT_FRAC = {1: 0.0876, 2: 0.1583, 3: 0.1792, 4: 0.2456, 5: 0.2916,
                  6: 0.3291, 7: 0.4001, 8: 0.4752, 9: 0.5293, 10: 0.5875,
                  11: 0.7211, 12: 0.7373, 13: 0.8205,
                  14: 0.8955}   # Zandvoort (bacinger/f1-circuits GPS; recalibrate from laps)
MONZA_FRAC = {1: 0.1712, 2: 0.1829, 3: 0.2664, 4: 0.3832, 5: 0.3953,
              6: 0.4537, 7: 0.5079, 8: 0.6956, 9: 0.7122, 10: 0.7289,
              11: 0.9124}   # Monza (bacinger/f1-circuits GPS; recalibrate from laps)
BAKU_FRAC = {1: 0.0376, 2: 0.096, 3: 0.2462, 4: 0.2961, 5: 0.3379,
             6: 0.3544, 7: 0.3962, 8: 0.4417, 9: 0.4459, 10: 0.4495,
             11: 0.4616, 12: 0.4738, 13: 0.5363, 14: 0.5739, 15: 0.6198,
             16: 0.6781, 17: 0.7157, 18: 0.7533, 19: 0.7825,
             20: 0.8411}   # Baku City Circuit (bacinger/f1-circuits GPS; recalibrate from laps)
SINGAPORE_FRAC = {1: 0.0837, 2: 0.1043, 3: 0.125, 4: 0.1543, 5: 0.2128,
                  6: 0.2964, 7: 0.3675, 8: 0.4007, 9: 0.4503, 10: 0.538,
                  11: 0.5707, 12: 0.5874, 13: 0.6288, 14: 0.7456, 15: 0.7874,
                  16: 0.8837, 17: 0.8956, 18: 0.9542,
                  19: 0.9791}   # Marina Bay (bacinger/f1-circuits GPS; recalibrate from laps)
AUSTIN_FRAC = {1: 0.1208, 2: 0.1668, 3: 0.2086, 4: 0.2253, 5: 0.242,
               6: 0.2628, 7: 0.3004, 8: 0.3212, 9: 0.3254, 10: 0.3754,
               11: 0.4876, 12: 0.6839, 13: 0.7215, 14: 0.7462, 15: 0.7753,
               16: 0.8167, 17: 0.825, 18: 0.8626, 19: 0.9127,
               20: 0.9707}   # Circuit of the Americas (bacinger/f1-circuits GPS; recalibrate from laps)
VEGAS_FRAC = {1: 0.0458, 2: 0.0583, 3: 0.0917, 4: 0.1167, 5: 0.275, 6: 0.325, 7: 0.35, 8: 0.3625, 9: 0.3833, 10: 0.4583, 11: 0.5083, 12: 0.5375, 13: 0.6333, 14: 0.8542, 15: 0.8625, 16: 0.875, 17: 0.9875}   # Las Vegas (GPS ICP, cross-section-centred onto reference ribbon)
QATAR_FRAC = {1: 0.1167, 2: 0.175, 3: 0.2167, 4: 0.2917, 5: 0.3208, 6: 0.3792, 7: 0.4542, 8: 0.4917, 9: 0.5167, 10: 0.5583, 11: 0.5917, 12: 0.675, 13: 0.7083, 14: 0.7458, 15: 0.8083, 16: 0.8917}   # Lusail (bacinger/f1-circuits GPS, ICP-aligned to reference)
MEXICO_FRAC = {1: 0.28, 2: 0.3006, 3: 0.313, 4: 0.4675, 5: 0.4923,
               6: 0.5334, 7: 0.6086, 8: 0.6336, 9: 0.6544, 10: 0.6961,
               11: 0.717, 12: 0.8465, 13: 0.892, 14: 0.8755, 15: 0.9084,
               16: 0.9333, 17: 0.9624}   # Hermanos Rodriguez (bacinger/f1-circuits GPS; recalibrate from laps)
CORNER_FRAC_BY_TRACK = {"br-1940": CORNER_FRAC, "ae-2009": YAS_FRAC,
                        "es-1991": BARCA_FRAC, "au-1953": MELB_FRAC,
                        "cn-2004": SHANGHAI_FRAC, "jp-1962": SUZUKA_FRAC,
                        "bh-2002": BAHRAIN_FRAC, "sa-2021": SAUDI_FRAC,
                        "us-2022": MIAMI_FRAC, "it-1953": IMOLA_FRAC,
                        "es-2026": MADRING_FRAC, "mc-1929": MONACO_FRAC,
                        "at-1969": AUSTRIA_FRAC, "gb-1948": SILVERSTONE_FRAC,
                        "be-1925": SPA_FRAC, "hu-1986": HUNGARY_FRAC,
                        "nl-1948": ZANDVOORT_FRAC, "it-1922": MONZA_FRAC,
                        "az-2016": BAKU_FRAC,
                        "sg-2008": SINGAPORE_FRAC,
                        "us-2012": AUSTIN_FRAC,
                        "mx-1962": MEXICO_FRAC,
                        "qa-2004": QATAR_FRAC,
                        "us-2023": VEGAS_FRAC}


def corners_for(track):
    """Corner fractions for a circuit id, defaulting to Interlagos."""
    return CORNER_FRAC_BY_TRACK.get(track, CORNER_FRAC)


def load(csv_path):
    df = pd.read_csv(csv_path)
    # keep only rows where the car is actually on a lap
    df = df[(df["lap"] > 0) & (df["lap_distance_m"] >= 0)].copy()
    return df


def lap_summary(df):
    """Best available lap time per lap: max running lap_time_ms seen on that lap."""
    out = []
    for lap, g in df.groupby("lap"):
        out.append({"lap": int(lap),
                    "time_s": g["lap_time_ms"].max() / 1000.0,
                    "max_dist": g["lap_distance_m"].max(),
                    "samples": len(g)})
    s = pd.DataFrame(out)
    if s.empty:
        return s
    # a "complete" lap covers nearly the full track length seen in the file
    track_len = s["max_dist"].max()
    s["complete"] = s["max_dist"] > 0.98 * track_len
    return s.sort_values("time_s")


def _select_pass(g):
    """One lap number can hold several physical passes over the track when the
    game's lap counter doesn't advance (flashbacks, session resets, telemetry
    glitches). Plotting all passes sorted by distance interleaves them into a
    filled band, so split on the big backward distance jumps (start/finish
    crossings) and keep the single pass that achieved the lap's max running
    time — i.e. the pass the lap summary reports."""
    g = g.reset_index(drop=True)
    d = g["lap_distance_m"].values
    resets = np.where(np.diff(d) < -1000.0)[0] + 1
    if len(resets) == 0:
        return g
    bounds = [0, *resets.tolist(), len(g)]
    passes = [g.iloc[bounds[i]:bounds[i + 1]] for i in range(len(bounds) - 1)]
    best_idx = int(g["lap_time_ms"].values.argmax())
    for p in passes:
        if p.index[0] <= best_idx <= p.index[-1]:
            return p
    return max(passes, key=len)


def _forward_only(g):
    """Keep the most recent pass over each point: a sample survives only if its
    distance is less than every distance that comes after it. A rewind/flashback
    re-covers ground already driven, so this drops the aborted earlier pass —
    including the slow-down that triggered the flashback — and keeps the clean
    re-driven line, leaving one strictly-increasing trace with no seam spike."""
    d = g["lap_distance_m"].values
    later_min = np.minimum.accumulate(d[::-1])[::-1]          # later_min[i] = min(d[i:])
    next_min = np.concatenate((later_min[1:], [np.inf]))      # min of everything after i
    return g[d < next_min]


def get_lap(df, lap_num):
    g = df[df["lap"] == lap_num]
    g = _select_pass(g)          # pick the right pass across full-lap resets
    g = _forward_only(g)         # then drop sub-lap rewinds within that pass
    return g


def delta_time(lap_a, lap_b):
    """
    Real delta: both laps logged (running lap time) at each distance.
    Interpolate lap B's time onto lap A's distance points and subtract.
    Positive = B behind A at that point.
    """
    common_d = lap_a["lap_distance_m"].values
    t_a = lap_a["lap_time_ms"].values / 1000.0
    t_b = np.interp(common_d, lap_b["lap_distance_m"].values,
                    lap_b["lap_time_ms"].values / 1000.0)
    return common_d, t_b - t_a


def pick_laps(summary, laps=None):
    """Return (lap1, lap2) either from an explicit request or the two fastest
    complete laps. Raises ValueError if there aren't enough complete laps."""
    if laps:
        return int(laps[0]), int(laps[1])
    complete = summary[summary["complete"]]
    if len(complete) < 2:
        raise ValueError("Need at least two complete laps to compare. "
                         "Pass explicit laps to force a comparison.")
    return int(complete["lap"].iloc[0]), int(complete["lap"].iloc[1])


def _smooth(series, n, tight=False):
    """Take the integer-quantisation 'stairs' out of a channel with a light centred
    rolling mean, sized to the lap's sample count so corner detail is kept. `tight`
    uses a smaller window for on/off channels (throttle/brake) to preserve edges."""
    w = min(41, max(5, n // (600 if tight else 200)))
    return series.rolling(w, center=True, min_periods=1).mean()


def build_figure(sources, laps, colors=DEFAULT_COLORS, corners=None, labels=None):
    """Build the 6-panel engineer overlay comparing two laps.
    sources is (dfA, dfB) — the same dataframe twice for an intra-session compare,
    or two different sessions' dataframes to compare a lap across sessions.
    laps is (lapA, lapB); colors is (lapA, lapB) line colors; corners maps turn ->
    lap fraction; labels are the (lapA, lapB) legend names. Returns (figure, info)."""
    color1, color2 = colors
    corners = corners if corners is not None else CORNER_FRAC
    dfa, dfb = sources
    lap1_n, lap2_n = laps
    la, lb = labels if labels else (f"Lap {lap1_n}", f"Lap {lap2_n}")
    A = get_lap(dfa, lap1_n)
    B = get_lap(dfb, lap2_n)
    if len(A) < 2 or len(B) < 2:
        raise ValueError("Not enough data for one of the selected laps.")
    d, delta = delta_time(A, B)

    fig, ax = plt.subplots(6, 1, figsize=(20, 15), sharex=True,
                           gridspec_kw={"height_ratios": [3, 1.6, 1, 0.7, 1.1, 0.8]})

    na, nb = len(A), len(B)
    ax[0].plot(A["lap_distance_m"], _smooth(A["speed_kmh"], na), label=la, color=color1)
    ax[0].plot(B["lap_distance_m"], _smooth(B["speed_kmh"], nb), label=lb, color=color2)
    ax[0].set_ylabel("Speed (km/h)")
    ax[0].legend(loc="lower left")
    ax[0].set_title(f"Lap {lap1_n} vs Lap {lap2_n} - your own telemetry", pad=38)

    ax[1].plot(d, delta, color="purple")
    ax[1].axhline(0, color="black", lw=0.8)
    ax[1].set_ylabel("Delta (s)")
    # sign key with the (possibly long) lap/session name — centred above the panel
    # so it reads at any length and never collides with an axis label.
    ax[1].annotate(f"+ = {lb} behind", xy=(0.5, 1.0), xycoords="axes fraction",
                   ha="center", va="bottom", fontsize=9, color="0.4")
    net = float(delta[-1]) if len(delta) else 0.0
    ax[1].annotate(f"net at line: {net:+.3f}s", xy=(0.99, 0.06),
                   xycoords="axes fraction", ha="right",
                   bbox=dict(boxstyle="round", fc="lavender"))

    ax[2].plot(A["lap_distance_m"], _smooth(A["throttle"], na, tight=True) * 100, color=color1)
    ax[2].plot(B["lap_distance_m"], _smooth(B["throttle"], nb, tight=True) * 100, color=color2)
    ax[2].set_ylabel("Throttle %")

    ax[3].plot(A["lap_distance_m"], _smooth(A["brake"], na, tight=True) * 100, color=color1)
    ax[3].plot(B["lap_distance_m"], _smooth(B["brake"], nb, tight=True) * 100, color=color2)
    ax[3].set_ylabel("Brake %")   # console F1 gives full analog brake data

    ax[4].plot(A["lap_distance_m"], _smooth(A["rpm"], na), color=color1)
    ax[4].plot(B["lap_distance_m"], _smooth(B["rpm"], nb), color=color2)
    ax[4].set_ylabel("RPM")

    ax[5].plot(A["lap_distance_m"], A["gear"], color=color1, drawstyle="steps-post")
    ax[5].plot(B["lap_distance_m"], B["gear"], color=color2, drawstyle="steps-post")
    ax[5].set_ylabel("Gear")
    ax[5].set_xlabel("Lap distance (m)")

    for a in ax:
        a.grid(alpha=0.25)
    # turn markers: a dashed line at each corner and its own T# label. Every turn is
    # labelled individually (never merged) on ONE horizontal row; a label that would
    # collide with the previous one is slid sideways just enough to stay clear, while
    # its dashed line stays on the true corner position.
    track_len = float(A["lap_distance_m"].max())
    items = sorted(corners.items(), key=lambda kv: kv[1])
    for _, frac in items:
        for a in ax:
            a.axvline(frac * track_len, color="0.5", lw=0.6, ls=(0, (3, 3)), alpha=0.35)
    # place T# labels near their lines, resolving overlaps with minimal movement
    # (L2 isotonic / PAVA) so a crowded cluster stays centred on its corners instead
    # of every label sliding right off the one before it.
    min_sep = track_len * 0.011           # smallest gap between adjacent labels
    xs = [frac * track_len for _, frac in items]
    w = [x - i * min_sep for i, x in enumerate(xs)]
    blocks = []                           # [sum, count, mean]
    for v in w:
        blocks.append([v, 1, v])
        while len(blocks) > 1 and blocks[-2][2] > blocks[-1][2]:
            b = blocks.pop(); a = blocks.pop()
            s, n = a[0] + b[0], a[1] + b[1]
            blocks.append([s, n, s / n])
    z = []
    for b in blocks:
        z.extend([b[2]] * b[1])
    for i, (turn, _) in enumerate(items):
        ax[0].annotate(f"T{turn}", xy=(z[i] + i * min_sep, 1.02),
                       xycoords=("data", "axes fraction"),
                       ha="center", va="bottom", fontsize=7, color="0.4")
    fig.tight_layout()
    return fig, {"net_delta": net}


def render_png(sources, laps, colors=DEFAULT_COLORS, corners=None, labels=None):
    """Render the overlay to PNG bytes (used by the web UI). Non-interactive."""
    fig, info = build_figure(sources, laps, colors, corners, labels)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=RENDER_DPI, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue(), info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--laps", nargs=2, type=int, default=None,
                    help="two lap numbers to compare (default: two fastest complete)")
    args = ap.parse_args()

    df = load(args.csv)
    if df.empty:
        sys.exit("No lap data in this file - did the logger run while you drove?")

    summary = lap_summary(df)
    print("\nLaps in this session:")
    print(summary.to_string(index=False))

    try:
        lap1_n, lap2_n = pick_laps(summary, args.laps)
    except ValueError as e:
        sys.exit(str(e))

    fig, info = build_figure((df, df), (lap1_n, lap2_n))
    out = args.csv.replace(".csv", f"_lap{lap1_n}_vs_lap{lap2_n}.png")
    fig.savefig(out, dpi=150)
    print(f"\nNet delta at line: {info['net_delta']:+.3f}s")
    print(f"Chart saved: {out}")
    plt.show()


if __name__ == "__main__":
    main()
