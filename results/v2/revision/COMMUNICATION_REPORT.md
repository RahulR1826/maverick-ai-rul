# Communication measurement report

## Three quantities, never merged

1. **Analytical estimate** (`comm.analytical_estimate_bytes`, manuscript v1 Eq. 5): C = 2 K R S with S = the serialized FP32 model size. A formula, not a measurement.
2. **Serialized application payload** (`measured.total_payload_bytes`): the sum of the `np.save` tensor blobs (Flower `ndarray_to_bytes` format) that were actually serialized and sent in every message.
3. **Socket bytes** (`measured.total_socket_bytes`): bytes accepted by `socket.send` on the sender and returned by `socket.recv_into` on the receiver (counted independently at both ends and asserted equal): payload + this implementation's framing (29-byte header with round, client id and sample count; 4-byte tensor count; 8-byte length per tensor).

TCP/IP headers, ACKs and retransmissions are **not measured** (would require packet capture) and are not included in any number.

## Transport and timing methodology

- Transport: TCP over the local loopback interface (127.0.0.1), one process; one TCP connection per client (TCP_NODELAY), server socket on an ephemeral port. Clients train sequentially on one GPU; each message is sent by a helper thread while the receiving side reads it, so send and receive overlap as on a real link.
- The FedAvg computation uses what crossed the socket: clients load the RECEIVED global tensors; the server averages the RECEIVED client tensors weighted by the RECEIVED sample counts.
- Timing: `time.perf_counter` around serialization, around the transfer (first `send` call until the receiver holds the complete message) and around deserialization. Communication time per round = sum over the 2K messages (sequential clients).
- **This is a local network benchmark.** Loopback has no bandwidth limit, propagation delay or loss; the timings do not represent airline, ground-station or satellite links and only show the software (serialization + kernel copy) cost.

Model: 215,681 parameters in 12 tensors; raw FP32 tensor bytes 862,724; serialized payload S = 864,260 B (+1536 B of .npy headers).

## Fixed-compute sweep: analytical vs measured

| experiment | R | E | n_runs | analytical 2KRS bytes | serialized payload bytes (measured) | framing bytes (measured) | server sent model bytes | clients received model bytes | clients sent update bytes | server received update bytes | total socket bytes | messages | serialize s total (median over seeds) | deserialize s total (median) | transfer s total (median) | per-message transfer ms (median) | communication s total (median) | TCP/IP headers |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fixed_compute_reset | 5 | 20 | 5 | 43213000 | 43213000 | 6450 | 21609725 | 21609725 | 21609725 | 21609725 | 43219450 | 50 | 0.0197 | 0.036 | 0.044 | 0.62 | 0.094 | not measured |
| fixed_compute_reset | 10 | 10 | 5 | 86426000 | 86426000 | 12900 | 43219450 | 43219450 | 43219450 | 43219450 | 86438900 | 100 | 0.0415 | 0.0816 | 0.1102 | 0.622 | 0.214 | not measured |
| fixed_compute_reset | 20 | 5 | 5 | 172852000 | 172852000 | 25800 | 86438900 | 86438900 | 86438900 | 86438900 | 172877800 | 200 | 0.2648 | 0.6447 | 0.7958 | 1.27 | 1.731 | not measured |
| fixed_compute_reset | 25 | 4 | 5 | 216065000 | 216065000 | 32250 | 108048625 | 108048625 | 108048625 | 108048625 | 216097250 | 250 | 0.1593 | 0.3421 | 0.4595 | 0.584 | 0.961 | not measured |
| fixed_compute_reset | 50 | 2 | 5 | 432130000 | 432130000 | 64500 | 216097250 | 216097250 | 216097250 | 216097250 | 432194500 | 500 | 0.2892 | 0.6118 | 0.8064 | 0.6 | 1.689 | not measured |
| fixed_compute_reset | 100 | 1 | 5 | 864260000 | 864260000 | 129000 | 432194500 | 432194500 | 432194500 | 432194500 | 864389000 | 1000 | 1.8881 | 4.5273 | 5.9985 | 1.814 | 12.586 | not measured |
| fixed_compute_persist | 5 | 20 | 5 | 43213000 | 43213000 | 6450 | 21609725 | 21609725 | 21609725 | 21609725 | 43219450 | 50 | 0.0179 | 0.0359 | 0.0327 | 0.6 | 0.089 | not measured |
| fixed_compute_persist | 10 | 10 | 5 | 86426000 | 86426000 | 12900 | 43219450 | 43219450 | 43219450 | 43219450 | 86438900 | 100 | 0.0355 | 0.0685 | 0.1049 | 0.589 | 0.208 | not measured |
| fixed_compute_persist | 20 | 5 | 5 | 172852000 | 172852000 | 25800 | 86438900 | 86438900 | 86438900 | 86438900 | 172877800 | 200 | 0.29 | 0.7073 | 0.9284 | 1.33 | 1.926 | not measured |
| fixed_compute_persist | 25 | 4 | 5 | 216065000 | 216065000 | 32250 | 108048625 | 108048625 | 108048625 | 108048625 | 216097250 | 250 | 0.2353 | 0.5261 | 0.6838 | 0.734 | 1.445 | not measured |
| fixed_compute_persist | 50 | 2 | 5 | 432130000 | 432130000 | 64500 | 216097250 | 216097250 | 216097250 | 216097250 | 432194500 | 500 | 0.178 | 0.3367 | 0.4851 | 0.564 | 0.998 | not measured |
| fixed_compute_persist | 100 | 1 | 5 | 864260000 | 864260000 | 129000 | 432194500 | 432194500 | 432194500 | 432194500 | 864389000 | 1000 | 0.3485 | 0.6654 | 0.7954 | 0.558 | 1.826 | not measured |


## Raw-data size (what centralising the training data would move)

Computed from the actual arrays (`X_train.nbytes + y_train.nbytes`, float32), MB = 10^6 B, MiB = 2^20 B. No metadata (engine ids, cycle numbers, scaler parameters) is included.

| data | training windows | window shape | window features bytes | window labels bytes | windows total MB (10^6) | windows total MiB | per-cycle table rows | per-cycle table bytes (features+label) | per-cycle table MB | per-cycle table MiB |
|---|---|---|---|---|---|---|---|---|---|---|
| FD001+FD002 (90 + 90 engines) | 31848 | 30x17 | 64969920 | 127392 | 65.0973 | 62.0816 | 37068 | 2668896 | 2.6689 | 2.5453 |
| FD002 (234 training engines) | 41314 | 30x17 | 84280560 | 165256 | 84.4458 | 80.5338 | 48100 | 3463200 | 3.4632 | 3.3028 |


Correction of manuscript v1: the sentence that moving the raw training windows needs about 1.3 MB is wrong. The 15,630 FD001 training windows (30 x 17, float32) occupy 31,885,200 B of features plus 62,520 B of labels = 31.95 MB (30.47 MiB). The 1.3 MB value corresponds to a different representation: the un-windowed per-cycle table of the 90 training engines (18,240 rows x (17 features + 1 label) x 4 B = 1,313,280 B = 1.31 MB), from which the windows can be rebuilt. Shipping raw data once and exchanging model updates every round are different data-transfer scenarios (one-off bulk transfer of privately owned data vs repeated transfer of model parameters), so a byte comparison alone does not decide between them; FedAvg's motivation here is data ownership, not bandwidth.

