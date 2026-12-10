"""命令行入口：serve 启动沙盘，generate 生成示例数据，acceptance 跑验收。"""

from __future__ import annotations

import argparse
import sys
import time

from .dataset import build_dataset, write_csv, N_TRIPS
from .server import serve


def main(argv=None):
    parser = argparse.ArgumentParser(prog="transit-sandbox")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_serve = sub.add_parser("serve", help="启动 Web 沙盘")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)

    p_gen = sub.add_parser("generate", help="生成示例行程 CSV")
    p_gen.add_argument("--out", default="data/sample_trips_60k.csv")
    p_gen.add_argument("--n", type=int, default=N_TRIPS)

    sub.add_parser("acceptance", help="跑全部验收（确定性/速度/断线/切换）")
    p_conn = sub.add_parser("connect-acceptance",
                            help="接驳放行三关（分区混批 parity / 30 封存带 / 并发 P95）")
    p_conn.add_argument("--duration", type=float, default=5.0,
                        help="并发压测持续秒数（默认 5）")
    p_conn.add_argument("--rate", type=int, default=40,
                        help="每个分区每秒修订数（默认 40）")

    args = parser.parse_args(argv)
    if args.cmd == "serve":
        serve(args.host, args.port)
    elif args.cmd == "generate":
        t0 = time.perf_counter()
        ds = build_dataset(args.n)
        write_csv(ds, args.out)
        print(f"已写出 {len(ds.trips) + len(ds.eval_trips)} 条行程到 {args.out}（{time.perf_counter() - t0:.2f}s）")
    elif args.cmd == "acceptance":
        from tests.acceptance import run_all
        ok = run_all()
        sys.exit(0 if ok else 1)
    elif args.cmd == "connect-acceptance":
        from tests.connect_acceptance import run_all
        ok = run_all(duration_s=args.duration, rate_per_zone=args.rate)
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
