"""Run check.certify with other (p, steps_per_slab, Nc) on one submission to choose the pinned checker settings."""
import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root))
import check  # noqa: E402

sub = check.load_submission(sys.argv[1])
for spec in sys.argv[2:]:
    p, m, nc = (int(x) for x in spec.split(','))
    chk = dict(check.CHECKER, p=p, steps_per_slab=m, Nc=nc)
    r = check.certify(sub, chk=chk, log=None)
    keys = ("M_cert", "M_estimate", "err_residual", "err_tail", "fft_size", "seconds", "diverged", "t_stop")
    print(json.dumps({"p": p, "m": m, "Nc": nc, **{k: r[k] for k in keys if k in r}}), flush=True)
