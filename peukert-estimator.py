#!/usr/bin/env python3
"""Peukert Constant estimator from PowerSafe ECM discharge tables.

Reads constant-current discharge data for EC-M cells at 1.75 and 1.81 VPC
and computes the Peukert exponent ``k`` for every cell type and every pair
of discharge times.  Produces summary tables to show whether *k* is stable
across the product line and across different time ranges.

Peukert's Law:  t = H * (C / (I * H)) ^ k

For any two data points (t1, I1) and (t2, I2):
    I1^k * t1 = I2^k * t2
    k = log(t2 / t1) / log(I1 / I2)

Also estimates the SoC curve knee exponent ``gamma`` used by the
Battery Rundown UDT's voltage-derived State of Charge model:

    V(tau) = V_empty + (V_loaded - V_empty) * (1 - tau) ^ (1 / gamma)

where ``tau`` is the fraction of capacity discharged.  The two
published end-voltage tables provide the calibration: at constant
current, capacity used is proportional to time, so the time to reach
1.81 VPC divided by the time to reach 1.75 VPC at the same current is
the tau at which the cell crosses 1.81 VPC -- a directly measured
point on the V(tau) curve, deep in the knee region where the rundown
alarms operate.

References:
    PowerSafe ECM Performance Specs  US-ECM-PS-AA  August 2016
"""

from __future__ import division, print_function
import math
import sys

# ---------------------------------------------------------------------------
# Raw table data from the PowerSafe ECM datasheet
# ---------------------------------------------------------------------------
# Times in hours (first three columns are minutes)
TIMES = [
    1 / 60,  # 1 min
    0.25,    # 15 min
    0.5,     # 30 min
    1.0,     # 1 hr
    1.5,     # 1.5 hr
    2.0,     # 2 hr
    3.0,     # 3 hr
    4.0,     # 4 hr
    5.0,     # 5 hr
    8.0,     # 8 hr  (rated capacity reference)
    12.0,    # 12 hr
    24.0,    # 24 hr
    72.0,    # 72 hr
]

TIME_LABELS = [
    "1m", "15m", "30m",
    "1h", "1.5h", "2h", "3h", "4h", "5h",
    "8h", "12h", "24h", "72h",
]

# Each cell: (name, nominal_Ah_at_8h, [amps at each TIME])
CELLS_175 = [
    ("EC-5M",   215, [253, 180, 140, 100, 80,  67,  52,  43,  37,  27,  20,  12,   6]),
    ("EC-7M",   290, [364, 266, 204, 144, 113, 95,  72,  59,  51,  36,  27,  16,   7]),
    ("EC-9M",   365, [475, 351, 269, 188, 147, 122, 93,  76,  65,  46,  33,  20,   8]),
    ("EC-11M",  470, [594, 443, 340, 239, 187, 155, 118, 96,  82,  58,  42,  25,  11]),
    ("EC-13M",  525, [694, 511, 392, 274, 214, 177, 134, 109, 93,  65,  47,  28,  11]),
    ("EC-15M",  620, [812, 596, 455, 318, 249, 207, 157, 128, 110, 78,  56,  33,  14]),
    ("EC-17M",  670, [925, 690, 525, 364, 283, 233, 176, 142, 120, 84,  60,  34,  14]),
    ("EC-19M",  795, [981, 741, 573, 405, 318, 265, 202, 165, 141, 100, 72,  43,  18]),
    ("EC-21M",  850, [1068,802, 625, 443, 349, 290, 220, 179, 152, 106, 76,  45,  18]),
]

CELLS_181 = [
    ("EC-5M",   215, [183, 150, 120, 90,  73,  62,  49,  41,  36,  26,  20,  12,   6]),
    ("EC-7M",   290, [264, 219, 175, 128, 103, 87,  68,  56,  48,  35,  26,  16,   7]),
    ("EC-9M",   365, [344, 289, 229, 166, 133, 112, 86,  71,  61,  44,  32,  19,   8]),
    ("EC-11M",  470, [425, 364, 290, 211, 169, 143, 110, 91,  78,  56,  41,  25,  10]),
    ("EC-13M",  525, [497, 421, 334, 242, 193, 162, 125, 103, 88,  62,  46,  27,  11]),
    ("EC-15M",  620, [589, 493, 389, 282, 226, 190, 147, 121, 104, 74,  55,  33,  14]),
    ("EC-17M",  670, [659, 567, 448, 322, 256, 214, 163, 134, 114, 80,  58,  34,  14]),
    ("EC-19M",  795, [707, 607, 487, 357, 287, 242, 188, 155, 133, 95,  70,  42,  18]),
    ("EC-21M",  850, [774, 664, 534, 395, 317, 267, 206, 169, 145, 103, 75,  44,  18]),
]


# ---------------------------------------------------------------------------
# Peukert calculation
# ---------------------------------------------------------------------------
def peukert_k(t1, I1, t2, I2):
    """Return Peukert exponent k for two (hours, amps) data points."""
    if t1 <= 0 or t2 <= 0 or I1 <= 0 or I2 <= 0:
        return float("nan")
    if t1 == t2 or I1 == I2:
        return float("nan")
    return math.log(t2 / t1) / math.log(I1 / I2)


def predict_current(t_ref, I_ref, k, t_target):
    """Predict discharge current at t_target given a reference point and k.

    From Peukert's Law:  I_target = I_ref * (t_ref / t_target) ^ (1/k)
    """
    if t_target <= 0:
        return float("nan")
    return I_ref * (t_ref / t_target) ** (1.0 / k)


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------
def analyze(cells, label, min_t=0.5, max_t=8.0, ref_t=8.0):
    """Compute Peukert k for every cell and every time pair in [min_t, max_t].

    Returns a list of dicts suitable for tabulation.
    """
    # Indices within the given time range
    indices = [i for i, t in enumerate(TIMES) if min_t <= t <= max_t]
    ref_idx = None
    for i, t in enumerate(TIMES):
        if abs(t - ref_t) < 0.001:
            ref_idx = i
            break

    rows = []
    for name, ah, amps in cells:
        I_ref = amps[ref_idx]

        # k for every pair of times within the range
        pairwise_ks = []
        for a in range(len(indices)):
            for b in range(a + 1, len(indices)):
                ia, ib = indices[a], indices[b]
                k = peukert_k(TIMES[ia], amps[ia], TIMES[ib], amps[ib])
                if not math.isnan(k):
                    pairwise_ks.append(k)

        # k from each individual time to the reference time
        ref_ks = {}
        for i in indices:
            t = TIMES[i]
            if t == ref_t:
                continue
            k = peukert_k(t, amps[i], ref_t, I_ref)
            ref_ks[TIME_LABELS[i]] = k

        if pairwise_ks:
            mean_k = sum(pairwise_ks) / len(pairwise_ks)
            min_k = min(pairwise_ks)
            max_k = max(pairwise_ks)
            spread = max_k - min_k
        else:
            mean_k = min_k = max_k = spread = float("nan")

        rows.append({
            "name": name,
            "Ah": ah,
            "I_ref": I_ref,
            "Ah_ref": I_ref * ref_t,
            "ref_ks": ref_ks,
            "pairwise": pairwise_ks,
            "mean_k": mean_k,
            "min_k": min_k,
            "max_k": max_k,
            "spread": spread,
        })
    return rows


def print_k_matrix(rows, label):
    """Print k values: cell x time, plus pairwise statistics.

    Two sets of k are shown:

    1. **Reference-point k** (columns): computed from each discharge time to
       the 8-hour reference.  Easy to read but all anchored to a single
       measurement -- any noise in the 8h value biases every k.

    2. **Pairwise k** (summary below): computed from *every pair* of
       discharge times in the selected range.  Uses all available data, so
       it is unbiased by any single measurement.  The spread (max - min)
       measures how well Peukert's Law fits across the range -- a tight
       spread means the model is consistent; a wide spread means k changes
       with discharge rate (the model is only approximate).

       The pairwise max is usually larger than any single ref-point k
       because it includes short-time pairs (e.g. 30m -> 1h) where
       Peukert's Law genuinely breaks down and k is higher.
    """
    print("\n{}  k = log(t2 / t1) / log(I1 / I2)".format(label))
    print("  Reference-point k (each time -> 8h)")

    time_keys = ["30m", "1h", "1.5h", "2h", "3h", "4h", "5h"]
    header = "{:>8} {:>5} {:>5}".format("Cell", "Ah", "I_8h")
    for tk in time_keys:
        header += " {:>7}".format(tk)
    header += " {:>7} {:>7} {:>7}".format("r-mean", "r-min", "r-max")
    print("  " + header)
    print("  " + "-" * len(header))

    all_ref_means = []
    for row in rows:
        line = "  {:>8} {:>5} {:>5}".format(row["name"], row["Ah"], row["I_ref"])
        ks_in_row = []
        for tk in time_keys:
            k = row["ref_ks"].get(tk, float("nan"))
            if not math.isnan(k):
                line += " {:7.4f}".format(k)
                ks_in_row.append(k)
            else:
                line += " {:>7}".format("-")
        if ks_in_row:
            ref_mean = sum(ks_in_row) / len(ks_in_row)
            ref_min = min(ks_in_row)
            ref_max = max(ks_in_row)
            all_ref_means.append(ref_mean)
        else:
            ref_mean = ref_min = ref_max = float("nan")
        line += " {:7.4f} {:7.4f} {:7.4f}".format(ref_mean, ref_min, ref_max)
        print(line)

    if all_ref_means:
        grand_mean = sum(all_ref_means) / len(all_ref_means)
        print("  " + "-" * len(header))
        print("  {:>8} {:>5} {:>5} {:>45} {:7.4f}".format(
            "MEAN", "", "", "", grand_mean
        ))

    # Pairwise summary
    print()
    print("  Pairwise k (all time pairs in range, not just -> 8h)")
    pheader = "  {:>8} {:>7} {:>7} {:>7} {:>7}  {:>20}".format(
        "Cell", "mean", "min", "max", "spread", "max-pair"
    )
    print(pheader)
    print("  " + "-" * len(pheader))
    all_pairwise = []
    for row in rows:
        pws = row["pairwise"]
        if pws:
            pw_mean = sum(pws) / len(pws)
            pw_min = min(pws)
            pw_max = max(pws)
            # Find the pair that produced the max
            # Recompute to find it
            max_pair_str = ""
            # Actually we computed pairwise in analyze() but didn't store
            # which pair.  Just show the stats.
            all_pairwise.append(pw_mean)
        else:
            pw_mean = pw_min = pw_max = float("nan")
        print("  {:>8} {:7.4f} {:7.4f} {:7.4f} {:7.4f}".format(
            row["name"], pw_mean, pw_min, pw_max, pw_max - pw_min
        ))
    if all_pairwise:
        pw_grand = sum(all_pairwise) / len(all_pairwise)
        print("  " + "-" * len(pheader))
        print("  {:>8} {:7.4f}".format("MEAN", pw_grand))
    print()
    print("  The pairwise k is larger than the ref-point k because it")
    print("  weights short-time pairs equally.  Peukert's Law breaks down")
    print("  at high rates (internal resistance dominates), producing")
    print("  higher k for pairs involving short discharge times.  The")
    print("  spread measures this departure from an ideal constant-k model.")


def print_prediction_table(rows, k_test, label):
    """Show how well a given k predicts discharge currents."""
    print("\n{}  Predicted vs actual currents with k = {:.2f}".format(label, k_test))
    header = "{:>8} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7}".format(
        "Cell", "t_1h", "I_act", "I_pred", "err%",
        "t_5h", "I_act", "I_pred", "err%"
    )
    # Need a wider format
    header = ("{:>8} " + "{:>7} {:>7} {:>7} {:>6}  " * 2).format(
        "Cell",
        "t_1h", "I_act", "I_pred", "err%",
        "t_5h", "I_act", "I_pred", "err%",
    )
    print("  " + header)
    print("  " + "-" * len(header))

    for row in rows:
        I_ref = row["I_ref"]
        ref_ks = row["ref_ks"]

        # Predict at 1h and 5h
        parts = []
        for t_target, t_key in [(1.0, "1h"), (5.0, "5h")]:
            # Find actual current at this time
            i_target = None
            for i, t in enumerate(TIMES):
                if abs(t - t_target) < 0.001:
                    i_target = i
                    break
            # Get actual from the cells data
            I_actual = 0
            for cname, cah, camps in (CELLS_175 if "1.75" in label else CELLS_181):
                if cname == row["name"]:
                    I_actual = camps[i_target] if i_target is not None else 0
                    break

            I_pred = predict_current(8.0, I_ref, k_test, t_target)
            err = (I_pred - I_actual) / I_actual * 100 if I_actual else 0
            parts.append("{:>7} {:>7.0f} {:>7.1f} {:>5.0f}%".format(
                t_key, I_actual, I_pred, err
            ))

        print("  {:>8}  {}  {}".format(row["name"], parts[0], parts[1]))


def print_pairwise_spread(rows, label):
    """Show min/max k spread across all time pairs for each cell."""
    print("\n{}  Pairwise k spread (all pairs {:.0f}m - {:.0f}h)".format(
        label, TIMES[0] * 60, TIMES[-1]
    ))
    print("  {:>8} {:>7} {:>7} {:>7} {:>7}".format(
        "Cell", "mean", "min", "max", "spread"
    ))
    print("  " + "-" * 40)
    for row in rows:
        print("  {:>8} {:7.4f} {:7.4f} {:7.4f} {:7.4f}".format(
            row["name"], row["mean_k"], row["min_k"], row["max_k"], row["spread"]
        ))


# ---------------------------------------------------------------------------
# Curve knee exponent (gamma) for the voltage-derived SoC model
# ---------------------------------------------------------------------------
V_EMPTY = 1.75    # end-of-discharge anchor (VPC)
V_LOADED = 2.10   # plateau-top anchor: the Battery Rundown UDT's
                  # 'Cell Voltage Loaded' parameter (VPC)
V_KNEE = 1.81     # the second published end voltage (VPC)


def interp_time_at_current(times, amps, current):
    """Log-log interpolate the discharge time at 'current' from a table.

    Args:
        times: list of discharge hours.
        amps: list of currents, same order as 'times'.
        current: the current (A) to interpolate at.

    Returns:
        Hours to end voltage at 'current', or None outside the table.
    """
    pts = sorted(zip(amps, times))
    for (i1, t1), (i2, t2) in zip(pts, pts[1:]):
        if i1 <= current <= i2:
            if i1 == i2:
                return t1
            kk = math.log(t2 / t1) / math.log(i2 / i1)
            return t1 * (current / i1) ** kk
    return None


def gamma_rows(cells_175, cells_181, min_t=0.5, max_t=12.0):
    """Fit gamma for each cell at each published 1.75 VPC rate point.

    tau_81 = t_81(I) / t_75(I) is the fraction of (1.75 VPC basis)
    capacity used when the cell crosses 1.81 VPC; the model gives

        (V_KNEE - V_EMPTY) / (V_LOADED - V_EMPTY) = (1 - tau_81)^(1/gamma)
        gamma = log(1 - tau_81) / log(u_81)

    The 1.81 table is published at the same times (different currents),
    so t_81 at each 1.75-table current comes from log-log interpolation.

    Returns:
        List of dicts: name, Ah, and {time label: gamma}.
    """
    u81 = (V_KNEE - V_EMPTY) / (V_LOADED - V_EMPTY)
    by_name_181 = dict((name, amps) for name, _, amps in cells_181)
    rows = []
    for name, ah, amps in cells_175:
        amps81 = by_name_181[name]
        gammas = {}
        for i, t75 in enumerate(TIMES):
            if not (min_t <= t75 <= max_t):
                continue
            t81 = interp_time_at_current(TIMES, amps81, amps[i])
            if t81 is None:
                continue
            tau = t81 / t75
            if not (0.0 < tau < 1.0):
                continue
            gammas[TIME_LABELS[i]] = math.log(1.0 - tau) / math.log(u81)
        rows.append({"name": name, "Ah": ah, "gammas": gammas})
    return rows


def print_gamma_matrix(rows, window=("3h", "4h", "5h", "8h", "12h")):
    """Print gamma per cell and rate, with a substation-window mean.

    The high-rate columns under-read gamma because the model's fixed
    V_LOADED anchor ignores IR sag (the whole curve rides lower at
    high current); the 'window' mean covers the rates a substation
    bank actually sees.
    """
    print("\nSoC curve knee exponent gamma "
          "(V_loaded={:.2f}, V_empty={:.2f}, via the 1.81 VPC crossing)"
          .format(V_LOADED, V_EMPTY))
    time_keys = ["30m", "1h", "1.5h", "2h", "3h", "4h", "5h", "8h", "12h"]
    header = "{:>8} {:>5}".format("Cell", "Ah")
    for tk in time_keys:
        header += " {:>6}".format(tk)
    header += " {:>8}".format("win-mean")
    print("  " + header)
    print("  " + "-" * len(header))
    win_means = []
    for row in rows:
        line = "  {:>8} {:>5}".format(row["name"], row["Ah"])
        for tk in time_keys:
            g = row["gammas"].get(tk)
            line += " {:6.2f}".format(g) if g is not None else " {:>6}".format("-")
        win = [row["gammas"][tk] for tk in window if tk in row["gammas"]]
        if win:
            wm = sum(win) / len(win)
            win_means.append(wm)
            line += " {:8.2f}".format(wm)
        else:
            line += " {:>8}".format("-")
        print(line)
    if win_means:
        print("  " + "-" * len(header))
        print("  {:>8} window ({}) grand mean: {:.2f}".format(
            "MEAN", "-".join((window[0], window[-1])),
            sum(win_means) / len(win_means)))
    print()
    print("  Implication at the mid-plateau (per-cell, V_loaded anchor {:.2f}):"
          .format(V_LOADED))
    print("  {:>7} {:>16} {:>22}".format(
        "gamma", "V at 50% DoD", "SoC read at 2.00 VPC"))
    for g in (1.5, 1.8, 2.0, 4.0):
        v50 = V_EMPTY + (V_LOADED - V_EMPTY) * 0.5 ** (1.0 / g)
        soc = 100.0 * ((2.00 - V_EMPTY) / (V_LOADED - V_EMPTY)) ** g
        print("  {:7.1f} {:13.3f} V {:20.0f}%".format(g, v50, soc))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("=" * 72)
    print("PowerSafe ECM Peukert Constant Analysis")
    print("=" * 72)
    print()
    print("Reference: PowerSafe ECM Performance Specs US-ECM-PS-AA August 2016")
    print("Rated capacity at 8-hour rate to specified end-voltage per cell.")
    print()

    # ----- 1.75 VPC -----
    rows_175 = analyze(CELLS_175, "1.75 VPC", min_t=0.5, max_t=8.0)
    print_k_matrix(rows_175, "--- 1.75 VPC ---")

    # ----- 1.81 VPC -----
    rows_181 = analyze(CELLS_181, "1.81 VPC", min_t=0.5, max_t=8.0)
    print_k_matrix(rows_181, "\n\n--- 1.81 VPC ---")

    # ----- Prediction accuracy -----
    print("\n\n" + "=" * 72)
    print("Prediction Accuracy")
    print("=" * 72)
    for k_test in [1.25, 1.40, 1.50, 1.55, 1.60]:
        # Rebuild rows with full range for prediction check
        rows = analyze(CELLS_175, "1.75 VPC", min_t=0.5, max_t=8.0)
        print_prediction_table(rows, k_test, "1.75 VPC  k={:.2f}".format(k_test))
        print()

    # ----- Consistency across cell sizes -----
    print("\n" + "=" * 72)
    print("Consistency Across Cell Sizes (1.75 VPC, 0.5h - 8h range)")
    print("=" * 72)
    print_pairwise_spread(rows_175, "1.75 VPC")

    # ----- k by time range -----
    print("\n" + "=" * 72)
    print("k by Time Range (EC-5M, 1.75 VPC)")
    print("=" * 72)
    print("  {:>12} {:>7} {:>7} {:>7}".format("Range", "k_mean", "k_min", "k_max"))
    print("  " + "-" * 36)
    for min_t, max_t, desc in [
        (0.5, 1.0, "0.5h - 1h"),
        (1.0, 2.0, "1h - 2h"),
        (1.0, 5.0, "1h - 5h"),
        (1.0, 8.0, "1h - 8h"),
        (2.0, 8.0, "2h - 8h"),
        (3.0, 8.0, "3h - 8h"),
        (0.5, 8.0, "0.5h - 8h"),
    ]:
        rows = analyze(CELLS_175, "", min_t=min_t, max_t=max_t)
        r = rows[0]  # EC-5M
        print("  {:>12} {:7.4f} {:7.4f} {:7.4f}".format(
            desc, r["mean_k"], r["min_k"], r["max_k"]
        ))

    # ----- Curve knee exponent (gamma) -----
    print("\n" + "=" * 72)
    print("SoC Curve Knee Exponent (gamma) from the 1.75/1.81 VPC tables")
    print("=" * 72)
    print_gamma_matrix(gamma_rows(CELLS_175, CELLS_181))

    # ----- Best-fit recommendation -----
    print("\n" + "=" * 72)
    print("Recommendation")
    print("=" * 72)

    # Fit k for 1h-5h operating range across all cells at 1.75 VPC
    rows_op = analyze(CELLS_175, "", min_t=1.0, max_t=5.0)
    all_k = []
    for r in rows_op:
        all_k.extend(r["pairwise"])
    best_k = sum(all_k) / len(all_k)
    print("  Best-fit k (1h-5h range, all cells, 1.75 VPC): {:.4f}".format(best_k))
    print("  Mid-range k (0.5h-8h, all cells, 1.75 VPC):   {:.4f}".format(
        sum(r["mean_k"] for r in rows_175) / len(rows_175)
    ))

    # Show what happens at each k value
    print()
    ec5m = CELLS_175[0]
    I_8h = ec5m[2][9]
    I_1h_actual = ec5m[2][3]
    I_5h_actual = ec5m[2][8]
    print("  EC-5M (215 Ah) at 1.75 VPC: I(8h) = {} A".format(I_8h))
    print("  {:>8} {:>10} {:>10} {:>10} {:>10}".format(
        "k", "I_1h_pred", "I_1h_act", "I_5h_pred", "I_5h_act"
    ))
    for k in [1.25, 1.40, 1.50, 1.55, best_k]:
        pred_1h = predict_current(8.0, I_8h, k, 1.0)
        pred_5h = predict_current(8.0, I_8h, k, 5.0)
        print("  {:8.2f} {:10.1f} {:10} {:10.1f} {:10}".format(
            k, pred_1h, I_1h_actual, pred_5h, I_5h_actual
        ))

    print()
    print("Done.")


if __name__ == "__main__":
    main()
