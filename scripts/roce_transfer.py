#!/usr/bin/env python3
"""High-speed private-fabric TCP file transfer with SHA-256 verification.

Usage:
  Receiver (on spark-01 through spark-04):
    python3 roce_transfer.py recv --bind 198.51.100.11 --port 29701 --out /path/to/dst.bin

  Sender (on the source host):
    python3 roce_transfer.py send --host 198.51.100.11 --port 29701 --in /path/to/src.bin

Strictly binds to the explicitly specified private fabric IPv4 address (never 0.0.0.0)
and verifies both exact byte count and SHA-256 digest before atomically renaming `.part` -> final path.
"""

import argparse
import hashlib
import os
import socket
import struct
import sys
import time

CHUNK = 4 * 1024 * 1024  # 4 MiB chunks for high-throughput ConnectX-7 TCP
MAGIC = b"DS41XFR1"


def tune_sock(sock: socket.socket) -> None:
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    for opt in (socket.SO_SNDBUF, socket.SO_RCVBUF):
        try:
            sock.setsockopt(socket.SOL_SOCKET, opt, 16 * 1024 * 1024)
        except OSError:
            pass


def recv_exact(conn: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise EOFError(f"Connection closed after {len(buf)}/{n} bytes")
        buf.extend(chunk)
    return bytes(buf)


def cmd_recv(args: argparse.Namespace) -> int:
    if args.bind in ("0.0.0.0", "::", ""):
        raise ValueError("Refusing to bind 0.0.0.0; pass an explicit private fabric IP (e.g. 198.51.100.11)")
    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    part_path = args.out + ".part"

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((args.bind, args.port))
    srv.listen(1)
    srv.settimeout(args.timeout)
    print(f"[recv] listening on {args.bind}:{args.port} -> {args.out}", flush=True)
    conn, addr = srv.accept()
    srv.close()
    tune_sock(conn)
    conn.settimeout(args.timeout)

    hdr = recv_exact(conn, 16)
    magic, total_bytes = struct.unpack("<8sQ", hdr)
    if magic != MAGIC:
        raise ValueError(f"Bad transfer magic: {magic!r}")

    h = hashlib.sha256()
    got = 0
    t0 = time.perf_counter()
    with open(part_path, "wb") as f:
        while got < total_bytes:
            want = min(CHUNK, total_bytes - got)
            data = conn.recv(want)
            if not data:
                raise EOFError(f"Truncated transfer at {got}/{total_bytes} bytes")
            f.write(data)
            h.update(data)
            got += len(data)
    expected_sha = recv_exact(conn, 32)
    got_sha = h.digest()
    if got_sha != expected_sha:
        conn.sendall(b"BAD!")
        conn.close()
        try:
            os.remove(part_path)
        except OSError:
            pass
        raise RuntimeError(f"SHA-256 mismatch! expected={expected_sha.hex()} got={got_sha.hex()}")

    os.replace(part_path, args.out)
    conn.sendall(b"OKAY")
    conn.close()
    dt = max(time.perf_counter() - t0, 1e-6)
    gbps = (total_bytes / (1024**3)) / dt
    print(
        f"[recv] OK {args.out} ({total_bytes:,} B in {dt:.2f}s = {gbps:.2f} GiB/s) sha256={got_sha.hex()[:16]}...",
        flush=True,
    )
    return 0


def cmd_send(args: argparse.Namespace) -> int:
    total_bytes = os.path.getsize(args.input)
    deadline = time.perf_counter() + args.timeout
    conn = None
    while time.perf_counter() < deadline:
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.settimeout(10.0)
            s.connect((args.host, args.port))
            conn = s
            break
        except OSError:
            time.sleep(0.25)
    if conn is None:
        raise TimeoutError(f"Could not connect to {args.host}:{args.port} within {args.timeout}s")

    tune_sock(conn)
    conn.settimeout(args.timeout)
    conn.sendall(struct.pack("<8sQ", MAGIC, total_bytes))

    h = hashlib.sha256()
    sent = 0
    t0 = time.perf_counter()
    with open(args.input, "rb") as f:
        while sent < total_bytes:
            data = f.read(CHUNK)
            if not data:
                break
            conn.sendall(data)
            h.update(data)
            sent += len(data)
    if sent != total_bytes:
        raise RuntimeError(f"Short read from {args.input}: {sent}/{total_bytes}")
    digest = h.digest()
    conn.sendall(digest)
    ack = recv_exact(conn, 4)
    conn.close()
    if ack != b"OKAY":
        raise RuntimeError(f"Receiver rejected transfer: {ack!r}")
    dt = max(time.perf_counter() - t0, 1e-6)
    gbps = (total_bytes / (1024**3)) / dt
    print(
        f"[send] OK -> {args.host}:{args.port} ({total_bytes:,} B in {dt:.2f}s = {gbps:.2f} GiB/s) sha256={digest.hex()[:16]}...",
        flush=True,
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_r = sub.add_parser("recv")
    p_r.add_argument("--bind", required=True)
    p_r.add_argument("--port", type=int, required=True)
    p_r.add_argument("--out", required=True)
    p_r.add_argument("--timeout", type=float, default=600.0)

    p_s = sub.add_parser("send")
    p_s.add_argument("--host", required=True)
    p_s.add_argument("--port", type=int, required=True)
    p_s.add_argument("--in", dest="input", required=True)
    p_s.add_argument("--timeout", type=float, default=600.0)

    args = ap.parse_args()
    return cmd_recv(args) if args.cmd == "recv" else cmd_send(args)


if __name__ == "__main__":
    sys.exit(main())
