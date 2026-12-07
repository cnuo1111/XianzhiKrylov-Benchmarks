#!/usr/bin/env python3
"""Run the 7-strategy XianzhiKrylov vs Ginkgo single-GPU benchmark suite."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any


REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = REPO_ROOT / "configs"


def pick_tier_rounds(rows: int, nnz: int, block_size: int) -> tuple[int, int]:
    """Select (warmup, measured) rounds internally from matrix size."""
    stored_scalars = nnz * (block_size * block_size if block_size > 1 else 1)
    if rows >= 10_000_000 or stored_scalars >= 100_000_000:
        return (0, 1)
    if rows >= 1_000_000 or stored_scalars >= 10_000_000:
        return (2, 3)
    return (5, 5)


def round_ms(val: float | None) -> float | None:
    if val is None:
        return None
    return round(val, 4 if val < 1.0 else 3)


def safe_ratio(num: float | None, den: float | None) -> float | None:
    if num is None or den is None or den <= 0.0:
        return None
    return round(num / den, 3)


def render_xk_config(
    template_name: str,
    dest_path: Path,
    block_size: int,
    rtol: float,
    max_iter: int,
    restart: int,
) -> None:
    cfg = json.loads((CONFIG_DIR / template_name).read_text(encoding="utf-8"))
    cfg["block_size"] = block_size
    solver = cfg["solver"]
    solver["relative_tolerance"] = rtol
    solver["max_iterations"] = max_iter
    if "restart" in solver:
        solver["restart"] = restart
    dest_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")


def run_runner(cmd: list[str], out_path: Path, timeout_s: float) -> dict[str, Any]:
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {"status": "TIMEOUT", "error": f"timed out after {timeout_s:g}s"}

    if out_path.is_file():
        try:
            return json.loads(out_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            return {"status": "ERROR", "error": f"invalid runner JSON: {exc}"}

    err_text = (proc.stderr or proc.stdout or "").strip()
    low = err_text.lower()
    if "out of memory" in low or "memoryallocation" in low:
        return {"status": "OOM", "error": err_text[-400:] or "GPU out of memory"}
    return {
        "status": "ERROR",
        "error": err_text[-400:] if err_text else f"runner exited with code {proc.returncode}",
    }


def trim_arm_result(raw: dict[str, Any]) -> dict[str, Any]:
    status = str(raw.get("status", "ERROR"))
    if status == "CONVERGED":
        return {
            "status": "CONVERGED",
            "iterations": int(raw["iterations"]),
            "true_residual": raw["true_residual"],
            "setup_ms": round_ms(raw.get("setup_ms")),
            "solve_ms": round_ms(raw.get("solve_ms")),
            "total_ms": round_ms(raw.get("total_ms")),
        }
    if status in ("MAX_ITERATIONS", "BREAKDOWN", "STAGNATED", "RESIDUAL_MISMATCH"):
        out: dict[str, Any] = {
            "status": status,
            "iterations": int(raw.get("iterations", 0)),
            "true_residual": raw.get("true_residual"),
        }
        if raw.get("error"):
            out["error"] = raw["error"]
        return out
    return {
        "status": status,
        "error": raw.get("error") or status,
    }


def build_strategy_plan(
    is_spd: bool,
    rows: int,
    block_size: int,
    restart: int,
) -> list[dict[str, Any]]:
    plan: list[dict[str, Any]] = []

    # 1. csr_cg_jacobi
    if is_spd:
        plan.append({
            "id": "csr_cg_jacobi",
            "name": "CG + Jacobi",
            "skip_reason": None,
            "xk_template": "csr_cg_jacobi.json",
            "xk_block_size": 1,
            "gko_strategy": "csr_cg_jacobi",
        })
    else:
        plan.append({
            "id": "csr_cg_jacobi",
            "name": "CG + Jacobi",
            "skip_reason": "not_spd",
        })

    # 2. csr_bicgstab_jacobi
    plan.append({
        "id": "csr_bicgstab_jacobi",
        "name": "BiCGStab + Jacobi",
        "skip_reason": None,
        "xk_template": "csr_bicgstab_jacobi.json",
        "xk_block_size": 1,
        "gko_strategy": "csr_bicgstab_jacobi",
    })

    # 3. csr_bicgstab_ilu0_l0
    plan.append({
        "id": "csr_bicgstab_ilu0_l0",
        "name": "BiCGStab + ILU(0) L0",
        "skip_reason": None,
        "xk_template": "csr_bicgstab_ilu0_l0.json",
        "xk_block_size": 1,
        "gko_strategy": "csr_bicgstab_ilu0_l0",
    })

    # 4. csr_gmres_ilu0_l0
    plan.append({
        "id": "csr_gmres_ilu0_l0",
        "name": f"GMRES({restart}) + ILU(0) L0",
        "skip_reason": None,
        "xk_template": "csr_gmres_ilu0_l0.json",
        "xk_block_size": 1,
        "gko_strategy": "csr_gmres_ilu0_l0",
    })

    # 5. csr_gmres_ilu0_l2
    plan.append({
        "id": "csr_gmres_ilu0_l2",
        "name": f"GMRES({restart}) + ILU(0) L2",
        "skip_reason": None,
        "xk_template": "csr_gmres_ilu0_l2.json",
        "xk_block_size": 1,
        "gko_strategy": "csr_gmres_ilu0_l2",
    })

    # 6. bsr_fgmres_ilu0
    if block_size == 1:
        plan.append({
            "id": "bsr_fgmres_ilu0",
            "name": f"BSR FGMRES({restart}) + ILU(0)",
            "skip_reason": "block_size_not_specified",
        })
    elif rows % block_size != 0:
        plan.append({
            "id": "bsr_fgmres_ilu0",
            "name": f"BSR{block_size} FGMRES({restart}) + ILU(0)",
            "skip_reason": "rows_not_divisible",
        })
    elif block_size == 3:
        plan.append({
            "id": "bsr_fgmres_ilu0",
            "name": f"BSR3 FGMRES({restart}) + ILU(0) L0",
            "skip_reason": None,
            "xk_template": "bsr3_fgmres_ilu0_l0.json",
            "xk_block_size": 3,
            "gko_strategy": "bsr_fgmres_ilu0_l0",
        })
    else:
        plan.append({
            "id": "bsr_fgmres_ilu0",
            "name": f"BSR{block_size} FGMRES({restart}) + ILU(0) L2",
            "skip_reason": None,
            "xk_template": "bsr_fgmres_ilu0_l2.json",
            "xk_block_size": block_size,
            "gko_strategy": "bsr_fgmres_ilu0_l2",
        })

    # 7. bsr3_bicgstab_ilu0
    if block_size != 3:
        plan.append({
            "id": "bsr3_bicgstab_ilu0",
            "name": "BSR3 BiCGStab + ILU(0) L0",
            "skip_reason": "requires_block_size_3",
        })
    elif rows % 3 != 0:
        plan.append({
            "id": "bsr3_bicgstab_ilu0",
            "name": "BSR3 BiCGStab + ILU(0) L0",
            "skip_reason": "rows_not_divisible",
        })
    else:
        plan.append({
            "id": "bsr3_bicgstab_ilu0",
            "name": "BSR3 BiCGStab + ILU(0) L0",
            "skip_reason": None,
            "xk_template": "bsr3_bicgstab_ilu0.json",
            "xk_block_size": 3,
            "gko_strategy": "bsr3_bicgstab_ilu0",
        })

    return plan


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run 7-strategy XianzhiKrylov vs Ginkgo benchmark suite")
    p.add_argument("--matrix", required=True, type=Path, help="Input matrix (.mtx or PETSc binary)")
    p.add_argument("--format", default="auto", choices=["auto", "mtx", "petsc"], help="Matrix input format")
    p.add_argument("--rhs", type=Path, default=None, help="Optional RHS vector (.mtx or PETSc binary)")
    p.add_argument("--name", default=None, help="Matrix display name in report")
    p.add_argument("--xk-runner", required=True, type=Path, help="Path to xk_runner binary")
    p.add_argument("--gko-runner", required=True, type=Path, help="Path to gko_runner binary")
    p.add_argument("--output", required=True, type=Path, help="Output report JSON path")
    p.add_argument("--raw-output", type=Path, default=None, help="Optional raw per-round JSON path")
    p.add_argument("--block-size", type=int, default=1, choices=[1, 2, 3, 4, 5], help="BSR block size (default: 1)")
    p.add_argument("--spd", default="auto", choices=["auto", "true", "false"], help="SPD detection override")
    p.add_argument("--device", type=int, default=0, help="CUDA device ordinal")
    p.add_argument("--rtol", type=float, default=1e-8, help="Relative convergence tolerance")
    p.add_argument("--max-iter", type=int, default=1000, help="Maximum iterations")
    p.add_argument("--restart", type=int, default=30, help="GMRES/FGMRES restart dimension")
    p.add_argument("--warmup", type=int, default=None, help="Optional warmup round count override")
    p.add_argument("--measured", type=int, default=None, help="Optional measured round count override")
    p.add_argument("--timeout", type=float, default=300.0, help="Per-runner timeout in seconds")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    matrix_path = args.matrix.resolve()
    rhs_path = args.rhs.resolve() if args.rhs else None
    xk_runner = args.xk_runner.resolve()
    gko_runner = args.gko_runner.resolve()
    display_name = args.name or matrix_path.stem

    with tempfile.TemporaryDirectory(prefix="xk_suite_") as tmpdir_str:
        tmpdir = Path(tmpdir_str)
        inspect_json = tmpdir / "inspect.json"
        inspect_cmd = [
            str(xk_runner),
            "--matrix", str(matrix_path),
            "--format", args.format,
            "--inspect-only",
            "--output", str(inspect_json),
        ]
        inspect_proc = subprocess.run(
            inspect_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        if inspect_proc.returncode != 0 or not inspect_json.is_file():
            sys.stderr.write(inspect_proc.stderr or "matrix inspection failed\n")
            return 1
        profile = json.loads(inspect_json.read_text(encoding="utf-8"))

        rows = int(profile["rows"])
        nnz = int(profile["nnz"])
        detected_fmt = str(profile["format"])
        if args.spd == "true":
            is_spd = True
        elif args.spd == "false":
            is_spd = False
        else:
            is_spd = bool(profile["is_spd_candidate"])

        auto_warmup, auto_measured = pick_tier_rounds(rows, nnz, args.block_size)
        warmup = auto_warmup if args.warmup is None else args.warmup
        measured = auto_measured if args.measured is None else args.measured

        plan = build_strategy_plan(is_spd, rows, args.block_size, args.restart)

        gpu_name = "unknown"
        xk_version = "unknown"
        gko_version = "unknown"
        results: list[dict[str, Any]] = []
        raw_records: list[dict[str, Any]] = []

        for item in plan:
            sid = item["id"]
            sname = item["name"]
            if item["skip_reason"] is not None:
                results.append({
                    "id": sid,
                    "name": sname,
                    "status": "SKIPPED",
                    "reason": item["skip_reason"],
                })
                raw_records.append({
                    "id": sid,
                    "name": sname,
                    "status": "SKIPPED",
                    "reason": item["skip_reason"],
                })
                continue

            xk_cfg_path = tmpdir / f"{sid}_xk_cfg.json"
            render_xk_config(
                item["xk_template"],
                xk_cfg_path,
                item["xk_block_size"],
                args.rtol,
                args.max_iter,
                args.restart,
            )

            xk_out_path = tmpdir / f"{sid}_xk.json"
            xk_cmd = [
                str(xk_runner),
                "--matrix", str(matrix_path),
                "--format", detected_fmt,
                "--strategy", sid,
                "--config", str(xk_cfg_path),
                "--block-size", str(item["xk_block_size"]),
                "--device", str(args.device),
                "--warmup", str(warmup),
                "--measured", str(measured),
                "--rtol", f"{args.rtol:.17g}",
                "--output", str(xk_out_path),
            ]
            if rhs_path is not None:
                xk_cmd.extend(["--rhs", str(rhs_path)])

            gko_out_path = tmpdir / f"{sid}_gko.json"
            gko_cmd = [
                str(gko_runner),
                "--matrix", str(matrix_path),
                "--format", detected_fmt,
                "--strategy", item["gko_strategy"],
                "--device", str(args.device),
                "--warmup", str(warmup),
                "--measured", str(measured),
                "--rtol", f"{args.rtol:.17g}",
                "--max-iter", str(args.max_iter),
                "--restart", str(args.restart),
                "--output", str(gko_out_path),
            ]
            if rhs_path is not None:
                gko_cmd.extend(["--rhs", str(rhs_path)])

            xk_raw = run_runner(xk_cmd, xk_out_path, args.timeout)
            gko_raw = run_runner(gko_cmd, gko_out_path, args.timeout)

            if gpu_name == "unknown":
                for cand in (xk_raw.get("gpu"), gko_raw.get("gpu")):
                    if cand and cand != "unknown":
                        gpu_name = str(cand)
                        break
            if xk_version == "unknown" and xk_raw.get("version") and xk_raw.get("version") != "unknown":
                xk_version = str(xk_raw["version"])
            if gko_version == "unknown" and gko_raw.get("version") and gko_raw.get("version") != "unknown":
                gko_version = str(gko_raw["version"])

            xk_trimmed = trim_arm_result(xk_raw)
            gko_trimmed = trim_arm_result(gko_raw)

            speedup = None
            if xk_trimmed["status"] == "CONVERGED" and gko_trimmed["status"] == "CONVERGED":
                speedup = {
                    "setup": safe_ratio(gko_trimmed.get("setup_ms"), xk_trimmed.get("setup_ms")),
                    "solve": safe_ratio(gko_trimmed.get("solve_ms"), xk_trimmed.get("solve_ms")),
                    "total": safe_ratio(gko_trimmed.get("total_ms"), xk_trimmed.get("total_ms")),
                }

            results.append({
                "id": sid,
                "name": sname,
                "xianzhikrylov": xk_trimmed,
                "ginkgo": gko_trimmed,
                "speedup": speedup,
            })
            raw_records.append({
                "id": sid,
                "name": sname,
                "xianzhikrylov": xk_raw,
                "ginkgo": gko_raw,
            })

        xk_converged = [
            (r["id"], r["xianzhikrylov"]["total_ms"])
            for r in results
            if "xianzhikrylov" in r and r["xianzhikrylov"].get("status") == "CONVERGED"
        ]
        gko_converged = [
            (r["id"], r["ginkgo"]["total_ms"])
            for r in results
            if "ginkgo" in r and r["ginkgo"].get("status") == "CONVERGED"
        ]
        total_speedups = [
            r["speedup"]["total"]
            for r in results
            if r.get("speedup") and r["speedup"].get("total") is not None
        ]

        fastest_xk = None
        if xk_converged:
            best_id, best_ms = min(xk_converged, key=lambda kv: kv[1])
            fastest_xk = {"id": best_id, "total_ms": best_ms}

        fastest_ginkgo = None
        if gko_converged:
            best_id, best_ms = min(gko_converged, key=lambda kv: kv[1])
            fastest_ginkgo = {"id": best_id, "total_ms": best_ms}

        report = {
            "environment": {
                "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "gpu": gpu_name,
                "xianzhikrylov": xk_version,
                "ginkgo": gko_version,
            },
            "matrix": {
                "name": display_name,
                "format": detected_fmt,
                "rows": rows,
                "nnz": nnz,
                "spd": is_spd,
                "block_size": args.block_size,
                "rhs": "file" if rhs_path is not None else "generated_A_ones",
            },
            "protocol": {
                "rtol": args.rtol,
                "max_iter": args.max_iter,
                "restart": args.restart,
            },
            "results": results,
            "summary": {
                "fastest_xk": fastest_xk,
                "fastest_ginkgo": fastest_ginkgo,
                "best_speedup": max(total_speedups) if total_speedups else None,
            },
        }

        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

        if args.raw_output is not None:
            args.raw_output.parent.mkdir(parents=True, exist_ok=True)
            raw_payload = {
                "environment": report["environment"],
                "matrix_profile": profile,
                "internal_rounds": {"warmup": warmup, "measured": measured},
                "records": raw_records,
            }
            args.raw_output.write_text(json.dumps(raw_payload, indent=2) + "\n", encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
