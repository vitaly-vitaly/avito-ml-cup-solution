"""Build the upgraded v4 + LUPI Nonlinear Stage-2 Bundle (adding blocks['v4'] 21 user-cat/click alignment cols
+ strictly passing Cross-Fitted LUPI students into base_v!) for our 2.5-min GPU Nonlinear v4 Finale!"""

from pathlib import Path
import numpy as np

from tools.audit_v043_grand import qsm_loss
from tools.global_qsm_v2 import build_all_global_features
from tools.make_sub3 import zscore
from tools.score_global_choices import splits

NN = Path("artifacts/nn")
LUPI = Path("runs/v042/pod_pull/lupi_v043")
OUT = Path("runs/v042/waveG_assets")


def main():
    D = np.load(OUT / "v043_nonlinear_bundle.npz")
    Xv0, Xt0 = D["Xv"].astype(np.float32), D["Xt"].astype(np.float32)
    base_v = D["base_v"].astype(np.float64)
    base_t = D["base_t"].astype(np.float64)
    base_v_eval = D["base_v_eval"].astype(np.float64)
    s37_v = D["s37_v"].astype(np.float64)
    y_v, m_v, m_t = D["y_v"], D["m_v"], D["m_t"]
    uid_v, fid_v = D["uid_v"], D["fid_v"]
    fit_v, tune_v, late_v = splits()

    # Check which LUPI students improve base_v QSM_all & QSM_late (strictly out-of-sample!)
    qa0 = qsm_loss(base_v, y_v, m_v, m_v > 0)
    ql0 = qsm_loss(base_v, y_v, m_v, late_v)
    dvs, dts = [], []
    for name, orig in [
        ("LUPI_L1", "runs/seq/pod_sync2/L1"),
        ("LUPI_L2", "runs/seq/pod_sync2/L2"),
        ("LUPI_L3", "runs/seq/pod_sync2/L3"),
        ("LUPI_M4", "runs/takeover/2026-11-17/remote4090/M4"),
    ]:
        p = LUPI / name
        if (p / "val_scores.npy").exists() and (p / "test_scores.npy").exists():
            ov = np.load(f"{orig}/val_scores.npy").astype(np.float64)
            ot = np.load(f"{orig}/test_scores.npy").astype(np.float64)
            lv = np.load(p / "val_scores.npy").astype(np.float64)
            lt = np.load(p / "test_scores.npy").astype(np.float64)
            dv = zscore(lv, m_v) - zscore(ov, m_v)
            dt = zscore(lt, m_t) - zscore(ot, m_t)
            qa = qsm_loss(base_v + 0.15 * dv, y_v, m_v, m_v > 0) - qa0
            ql = qsm_loss(base_v + 0.15 * dv, y_v, m_v, late_v) - ql0
            print(f"  {name:8s} | +0.15*dz on base_v: dQSM all={qa:+.5f} late={ql:+.5f} | std v/t={dv.std():.4f}/{dt.std():.4f} ({100*dt.std()/max(dv.std(),1e-9):.1f}%)", flush=True)
            if qa < 0 and ql < 0:
                dvs.append(dv); dts.append(dt)

    if dvs:
        dz_v = np.mean(dvs, axis=0)
        dz_t = np.mean(dts, axis=0)
        # Pick clean conservative alpha (0.25) on passing LUPI mean delta
        base_v = base_v + 0.25 * dz_v
        base_v_eval = base_v_eval + 0.25 * dz_v
        base_t = base_t + 0.25 * dz_t
        print(f"Added {len(dvs)} passing LUPI models (+0.25*mean_dz) -> base QSM all={qsm_loss(base_v,y_v,m_v,m_v>0):.5f} late={qsm_loss(base_v,y_v,m_v,late_v):.5f}", flush=True)

    # Append blocks['v4'] (21 zero-drift user-category / user-click alignment cols!)
    blocks = build_all_global_features()
    Xv = np.hstack([Xv0, blocks["v4"][0]]).astype(np.float16)
    Xt = np.hstack([Xt0, blocks["v4"][1]]).astype(np.float16)
    out_p = OUT / "v043_nonlinear_v4_bundle.npz"
    np.savez(
        out_p,
        Xv=Xv, Xt=Xt, base_v=base_v.astype(np.float32), base_t=base_t.astype(np.float32),
        base_v_eval=base_v_eval.astype(np.float32), s37_v=s37_v.astype(np.float32),
        y_v=y_v, m_v=m_v, m_t=m_t, uid_v=uid_v, fid_v=fid_v,
    )
    print(f"Saved upgraded v4+LUPI Nonlinear bundle: Xv={Xv.shape} Xt={Xt.shape} -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
