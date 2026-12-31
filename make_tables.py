"""Writes results.tex (LaTeX macros and table rows) from results.json exported by the notebook."""
import json
import math
from pathlib import Path

here = Path(__file__).parent
r = json.loads((here / "results.json").read_text())
out = []


def macro(name, value):
    out.append(f"\\newcommand{{\\{name}}}{{{value}}}")


def sci(x, digits=1):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    if x == 0:
        return "$0$"
    e = int(math.floor(math.log10(abs(x))))
    m = x / 10 ** e
    return f"${m:.{digits}f}\\times10^{{{e}}}$"


def num(x, fmt):
    return "--" if x is None or (isinstance(x, float) and math.isnan(x)) else format(x, fmt)


def clean(label):
    return (label.replace("$\\alpha=1/L_{max}$", "$\\alpha=1/L_{\\max}$")
                 .replace("b=", "$b=$").replace("lr=", "lr $=$ ").replace("Adagrad", "AdaGrad"))


a = r["armijo_steps"]
macro("ARMIJO", f"before reaching machine precision, the median accepted step is ${a['median']:.2f}/L$, "
                f"{100 * a['share_gt2']:.0f}\\% of the steps exceed $2/L$ and the largest is ${a['max']:.0f}/L$.")

rows = [f"{d['method']} & {d['iterations']} & {d['passes']:.0f} & {d['time_ms']:.0f}\\\\" for d in r["deterministic_to_1e-10"]]
macro("DETTABLE", "\n".join(rows))

macro("SIGMASTAR", sci(r["sg_variance"]["at_wstar"]).strip("$"))
macro("SIGMAZERO", f"{r['sg_variance']['at_w0']:.1f}")

rows = []
for d in r["lambda_table"]:
    rows.append(f"{sci(d['lam'], 0)} & {d['kappa']:.1f} & {num(d['GD_iters'], '.0f')} & {num(d['Nesterov_iters'], '.0f')} & {d['val_RMSE']:.2g}\\\\")
macro("LAMTABLE", "\n".join(rows))

g = {d["features"]: d for d in r["generalization"]}
macro("TESTRMSEINT", f"{g['int']['test_RMSE']:.2f}")
macro("BASELINE", f"{r['baseline_test_rmse']:.1f}")
rows = []
for k, lab in [("raw", "Ridge, $\\Phi_{\\text{raw}}$"), ("int", "Ridge, $\\Phi_{\\text{int}}$")]:
    d = g[k]
    rows.append(f"{lab} & {d['d']} & {d['train_RMSE']:.2f} & {d['val_RMSE']:.2f} & {d['test_RMSE']:.2f} & {d['test_R2']:.6f}\\\\")
macro("GENTABLE", "\n".join(rows))

rows = []
for d in r["logistic"]["table"]:
    rows.append(f"{clean(d['method'])} & {num(d['passes_to_1e6'], '.0f')} & {num(d['time_s_to_1e6'], '.2f')}\\\\")
macro("LOGTABLE", "\n".join(rows))
macro("ACCADAM", f"{100 * r['logistic_acc_adam_1epoch']:.1f}\\%")
macro("ACCTEST", f"{100 * r['logistic']['test_acc']:.2f}\\%")

rows = []
for d in r["summary"]:
    cost = d["cost / iteration"].replace("O(nd^2 + d^3)", "$O(nd^2+d^3)$").replace(" + line search", " + LS").replace("O(nd)", "$O(nd)$").replace("O(bd)", "$O(bd)$")
    p6 = d["passes to 1e-6"]
    rows.append(f"{clean(d['method'])} & {cost} & {num(p6, '.3g')} & {num(d['time to 1e-6 (s)'], '.3f')} & "
                f"{num(d['passes to 1e-10'], '.0f')} & {sci(d['final rel. gap'])}\\\\")
macro("SUMTABLE", "\n".join(rows))

ap = r["application"]
lv = ap["levers_pct"]
macro("LEVERS", f"vehicle type {lv['vehicle_type']:.4f}\\%, road type {lv['road_type']:.4f}\\%, departure hour {lv['time_of_day']:.4f}\\%")
macro("NPAIRS", f"{ap['n_pairs']:,}".replace(",", "{,}"))
macro("CONSMED", f"{ap['consolidation_median']:.1f}")
macro("CONSIQR", f"{ap['consolidation_iqr'][0]:.1f}--{ap['consolidation_iqr'][1]:.1f}")
macro("PERUNITONE", f"{ap['per_unit_1']:.3f}")
macro("PERUNITTHIRTY", f"{ap['per_unit_30']:.4f}")
be = ap["break_even_median"]
macro("BEONE", f"{be['0.1']:.1f}")
macro("BETWO", f"{be['0.2']:.1f}")
macro("BETHREE", f"{be['0.3']:.1f}")

(here / "results.tex").write_text("\n".join(out) + "\n", encoding="utf-8")
print(f"wrote {len(out)} macros")

# ---- multiclass and delay (added sections)
r = json.loads((here / "results.json").read_text()); out2 = []
def m2(name, value): out2.append(f"\\newcommand{{\\{name}}}{{{value}}}")
mc = r["multiclass"]
m2("MCACC", f"{100 * mc['test_acc']:.1f}\\%")
m2("MCADAM", f"{100 * mc['acc_adam_1epoch']:.1f}\\%")
m2("MCEVZERO", sci(mc["ev0_min"]).strip("$"))
m2("MCEVLAM", sci(mc["ev_lam_min"]).strip("$"))
m2("MCL", f"{mc['L']:.3f}")
m2("MCTABLE", "\n".join(f"{clean(d['method'])} & {num(d['passes_to_1e6'], '.0f')} & {num(d['time_s_to_1e6'], '.2f')}\\\\" for d in mc["table"]))
cf = mc["confusion"]
m2("MCCONF", "\n".join(f"{lab} & " + " & ".join(str(v) for v in row) + "\\\\" for lab, row in zip(["low", "medium", "high"], cf)))
dl = r["delay"]
m2("DELAYKAPPA", f"{dl['kappa']:.1f}")
m2("DELAYGD", f"{dl['gd_iters']}")
m2("DELAYNES", f"{dl['nesterov_iters']}")
m2("DELAYRMSE", f"{dl['test_rmse']:.3f}")
m2("DELAYSTD", f"{dl['target_std']:.1f}")
m2("DELAYRTWO", f"{dl['test_r2']:.6f}")
m2("DELAYDT", f"{dl['traffic_delay_change']:.1f}")
m2("DELAYMEAN", f"{dl['mean_risk']:.1f}")
m2("DELAYCO", f"{dl['traffic_co2_change_pct']:.2f}")
m2("DELAYCOEF", ", ".join(f"{k} ${v:.3g}$" for k, v in dl["coef"].items()))
with open(here / "results.tex", "a", encoding="utf-8") as fh:
    fh.write("\n".join(out2) + "\n")
print(f"appended {len(out2)} macros")

# ---- parts B and C section
r = json.loads((here / "results.json").read_text()); out3 = []
def m3(name, value): out3.append(f"\\newcommand{{\\{name}}}{{{value}}}")
b = r["brief"]
m3("BCCOST", f"{b['mean_cost']:.0f}")
m3("BCFUEL", f"{100 * b['fuel_share']:.0f}")
m3("BCDRIVER", f"{100 * (1 - b['fuel_share']):.0f}")
m3("BCCONSEUR", f"{b['cons_eur']:.0f}")
m3("BCCONSPCT", f"{b['cons_eur_pct']:.1f}")
m3("BCROUTE", "\n".join(f"${k}$ & {v['co2']:.1f}\\% & {v['cost']:.1f}\\% & {v['delay']:.1f}\\\\" for k, v in b["route"].items()))
m3("BCCOTWO", f"{b['route']['0.2']['co2']:.1f}")
m3("BCCOSTTWO", f"{b['route']['0.2']['cost']:.1f}")
m3("BCTHR", f"{b['flag_thr']:.1f}")
m3("BCFLAG", f"{100 * b['flag_share']:.1f}")
m3("BCPREC", f"{b['flag_prec']:.3f}")
m3("BCREC", f"{b['flag_rec']:.3f}")
m3("BCUNFLAG", f"{100 * b['unflag']:.0f}")
m3("BCSENS", "\n".join(f"{d['fuel_eur_per_L']:.2f} & {d['driver_eur_per_h']:.0f} & {d['consolidation_saving_pct']:.1f}\\% & {d['cost_break_even_detour_pct']:.1f}\\%\\\\" for d in b["sens"]))
cs = [d["consolidation_saving_pct"] for d in b["sens"]]; be = [d["cost_break_even_detour_pct"] for d in b["sens"]]
m3("BCSENSCONS", f"{min(cs):.1f}--{max(cs):.1f}")
m3("BCSENSBE", f"{min(be):.1f}--{max(be):.1f}")
with open(here / "results.tex", "a", encoding="utf-8") as fh:
    fh.write("\n".join(out3) + "\n")
print(f"appended {len(out3)} macros")
