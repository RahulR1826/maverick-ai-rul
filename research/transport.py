"""
research/transport.py
---------------------
A real client-server communication path for FedAvg over local TCP loopback
(127.0.0.1), instrumented at the socket send/receive boundaries.

Purpose: replace the purely analytical ``C = 2 K R S`` communication figure by
MEASURED byte counts and timings of the bytes that actually cross a socket.
This is a LOCAL NETWORK BENCHMARK: server and clients run in one process on
one machine, the "network" is the operating-system loopback interface, and the
timings say nothing about airline/ground-station links (no bandwidth limit,
no latency, no loss).

What travels
    Every message = 29-byte header + body.
    header : magic b"FLRL" | msg type (1 = global model, 2 = client update) |
             round (u32) | client id (u32) | num_samples (u64) | body length (u64)
    body   : n_arrays (u32) | per array: length (u64) + ``np.save`` bytes
             (``allow_pickle=False``) -- byte-identical to Flower's
             ``ndarray_to_bytes`` for each tensor.
    The client update carries its sample count n_k in the header; the server
    uses the RECEIVED n_k and the RECEIVED (deserialised) tensors for the
    sample-weighted average.  Clients load the RECEIVED global tensors.

What is counted (per message, at both ends independently)
    payload_bytes      sum of the np.save tensor blobs (application payload;
                       equals ``comm.serialized_payload_bytes``)
    framing_bytes      header + array count + per-array length prefixes
    sent_bytes         bytes accepted by ``socket.send`` on the sender
    received_bytes     bytes returned by ``socket.recv_into`` on the receiver
                       (asserted equal to sent_bytes)
    serialize_s / deserialize_s   time.perf_counter around (de)serialisation
    transfer_s         perf_counter from the first ``send`` call to the moment
                       the receiver holds the complete message (one-way
                       transfer time through the loopback stack)

NOT counted: TCP/IP/Ethernet headers, ACKs, retransmissions, TLS.  Measuring
those would require packet capture (administrator rights on Windows); they are
reported as "not measured", never estimated into the totals.
"""

import io
import socket
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Tuple

import numpy as np

MAGIC = b"FLRL"
HDR = struct.Struct("<4sBIIQQ")         # 29 bytes
MSG_MODEL, MSG_UPDATE = 1, 2
TRANSPORT_LABEL = ("tcp_loopback: TCP over the local loopback interface (127.0.0.1), one process, "
                   "sequential clients; application bytes counted at socket send/recv")


def serialize_arrays(arrays: List[np.ndarray]) -> Tuple[bytes, int]:
    """Return (body, payload_bytes) with payload = sum of np.save blobs."""
    parts, payload = [struct.pack("<I", len(arrays))], 0
    for a in arrays:
        buf = io.BytesIO()
        np.save(buf, np.ascontiguousarray(a), allow_pickle=False)
        b = buf.getvalue()
        payload += len(b)
        parts.append(struct.pack("<Q", len(b)))
        parts.append(b)
    return b"".join(parts), payload


def deserialize_arrays(body: bytes) -> List[np.ndarray]:
    mv = memoryview(body)
    (n,) = struct.unpack_from("<I", mv, 0)
    off, out = 4, []
    for _ in range(n):
        (ln,) = struct.unpack_from("<Q", mv, off)
        off += 8
        out.append(np.load(io.BytesIO(mv[off:off + ln]), allow_pickle=False))
        off += ln
    if off != len(body):
        raise ValueError("Trailing bytes in message body")
    return out


def _send_all(sock: socket.socket, data: bytes) -> int:
    mv, sent = memoryview(data), 0
    while sent < len(data):
        n = sock.send(mv[sent:])
        if n <= 0:
            raise ConnectionError("socket.send returned 0")
        sent += n
    return sent


def _recv_exact(sock: socket.socket, n: int) -> Tuple[bytearray, int]:
    buf, got = bytearray(n), 0
    mv = memoryview(buf)
    while got < n:
        k = sock.recv_into(mv[got:], n - got)
        if k == 0:
            raise ConnectionError("connection closed while receiving")
        got += k
    return buf, got


class LoopbackFederation:
    """K client sockets connected to one server socket over 127.0.0.1."""

    def __init__(self, num_clients: int, host: str = "127.0.0.1"):
        self.k = int(num_clients)
        self.log: List[Dict] = []
        self._pool = ThreadPoolExecutor(max_workers=1)
        self._lsock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._lsock.bind((host, 0))
        self._lsock.listen(self.k)
        self.address = self._lsock.getsockname()
        self.client_socks: List[socket.socket] = []
        self.server_socks: Dict[int, socket.socket] = {}
        accepted: List[socket.socket] = []
        acc = threading.Thread(target=lambda: accepted.extend(self._lsock.accept()[0] for _ in range(self.k)))
        acc.start()
        for c in range(self.k):
            s = socket.create_connection(self.address)
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            s.sendall(struct.pack("<I", c))                   # client-id handshake (not counted)
            self.client_socks.append(s)
        acc.join()
        for s in accepted:
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            (cid,) = struct.unpack("<I", _recv_exact(s, 4)[0])
            self.server_socks[cid] = s
        if sorted(self.server_socks) != list(range(self.k)):
            raise ConnectionError("handshake failed")

    # ---------------------------------------------------------------- core
    def _transfer(self, src: socket.socket, dst: socket.socket, msg_type: int, rnd: int, cid: int,
                  n_samples: int, arrays: List[np.ndarray], direction: str) -> Tuple[List[np.ndarray], int]:
        t0 = time.perf_counter()
        body, payload = serialize_arrays(arrays)
        t1 = time.perf_counter()
        msg = HDR.pack(MAGIC, msg_type, rnd, cid, n_samples, len(body)) + body
        fut = self._pool.submit(_send_all, src, msg)         # sender runs concurrently with the receiver
        hdr_raw, got_h = _recv_exact(dst, HDR.size)
        magic, mtype, r_rnd, r_cid, r_n, blen = HDR.unpack(hdr_raw)
        if magic != MAGIC or mtype != msg_type or r_rnd != rnd or r_cid != cid:
            raise ValueError("Corrupted or out-of-order message header")
        body_rx, got_b = _recv_exact(dst, blen)
        t2 = time.perf_counter()
        sent = fut.result()
        out = deserialize_arrays(bytes(body_rx))
        t3 = time.perf_counter()
        received = got_h + got_b
        if sent != received or sent != len(msg):
            raise ConnectionError(f"byte count mismatch: sent {sent}, received {received}, message {len(msg)}")
        self.log.append({"round": rnd, "client_id": cid, "direction": direction,
                         "payload_bytes": payload, "framing_bytes": len(msg) - payload,
                         "sent_bytes": sent, "received_bytes": received,
                         "serialize_s": t1 - t0, "transfer_s": t2 - t1, "deserialize_s": t3 - t2,
                         "total_s": t3 - t0})
        return out, int(r_n)

    # ---------------------------------------------------------------- API
    def download(self, rnd: int, cid: int, arrays: List[np.ndarray]) -> List[np.ndarray]:
        """Server -> client c: global model.  Returns the tensors the CLIENT received."""
        out, _ = self._transfer(self.server_socks[cid], self.client_socks[cid], MSG_MODEL, rnd, cid, 0,
                                arrays, "download")
        return out

    def upload(self, rnd: int, cid: int, arrays: List[np.ndarray], n_samples: int) -> Tuple[List[np.ndarray], int]:
        """Client c -> server: local model + n_k.  Returns what the SERVER received."""
        return self._transfer(self.client_socks[cid], self.server_socks[cid], MSG_UPDATE, rnd, cid,
                              int(n_samples), arrays, "upload")

    def close(self) -> None:
        for s in list(self.client_socks) + list(self.server_socks.values()) + [self._lsock]:
            try:
                s.close()
            except OSError:
                pass
        self._pool.shutdown(wait=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def summarize_log(log: List[Dict]) -> Dict:
    """Totals and per-round aggregates of a transport log."""
    if not log:
        return {}
    import pandas as pd
    df = pd.DataFrame(log)
    up, down = df[df.direction == "upload"], df[df.direction == "download"]
    per_round = df.groupby(["round", "direction"]).agg(
        sent_bytes=("sent_bytes", "sum"), received_bytes=("received_bytes", "sum"),
        payload_bytes=("payload_bytes", "sum"), serialize_s=("serialize_s", "sum"),
        transfer_s=("transfer_s", "sum"), deserialize_s=("deserialize_s", "sum"),
        total_s=("total_s", "sum")).reset_index()
    return {
        "transport": TRANSPORT_LABEL,
        "server_sent_model_bytes": int(down.sent_bytes.sum()),
        "clients_received_model_bytes": int(down.received_bytes.sum()),
        "clients_sent_update_bytes": int(up.sent_bytes.sum()),
        "server_received_update_bytes": int(up.received_bytes.sum()),
        "total_upload_bytes": int(up.sent_bytes.sum()), "total_download_bytes": int(down.sent_bytes.sum()),
        "total_socket_bytes": int(df.sent_bytes.sum()),
        "total_payload_bytes": int(df.payload_bytes.sum()), "total_framing_bytes": int(df.framing_bytes.sum()),
        "n_messages": int(len(df)),
        "serialize_s_total": float(df.serialize_s.sum()), "deserialize_s_total": float(df.deserialize_s.sum()),
        "transfer_s_total": float(df.transfer_s.sum()), "communication_s_total": float(df.total_s.sum()),
        "transfer_s_median_per_message": float(df.transfer_s.median()),
        "transfer_s_p95_per_message": float(df.transfer_s.quantile(0.95)),
        "serialize_s_median_per_message": float(df.serialize_s.median()),
        "deserialize_s_median_per_message": float(df.deserialize_s.median()),
        "tcp_ip_header_bytes": "not measured (needs packet capture); not included in any total",
        "per_round": per_round.to_dict(orient="records"),
    }
