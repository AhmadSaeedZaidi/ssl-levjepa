# Play selector ONNX contract

The graph evaluates a team strategy at 2 Hz. The host retains Sumatra's referee, candidate viability, low-level skills, and role limits. It may request `q_values` alone for live selection.

## Tensors

| Name | Type | Shape | Meaning |
| --- | --- | --- | --- |
| `history` | FP32 | `[1, 16, 23, 26]` | Causal, time-major entity features, most recent row last |
| `valid` | Bool | `[1, 23]` | Ball and present robot slots are true |
| `legal_plays` | Bool | `[1, 6]` | Native is always legal. Non-native plays require running open play. |
| `q_values` | FP32 | `[1, 6]` | Discounted tactical utility in play ID order. Illegal plays have value `-1000000`. |
| `next_latent` | FP32 | `[1, 6, 96]` | One predicted pooled scene latent 500 ms after each play choice. The host can ignore illegal rows. |

The graph uses ONNX opset 17 and row-major layout. Batch size and capacity are fixed. Weights are embedded in a single file. The raw-state TD control preserves the output ABI. Its latent output is unused because it trains only the Q head.

## History packing

Use sixteen physics samples at exactly 20 Hz, ending 10 ms before the scheduled action tick. Slot zero is the ball. Sort robots by stable team name (`BLUE`, then `YELLOW`) and numeric ID, use the same slot across the sixteen frames, and zero all padded slots. The checked roster patterns are 6v6, 6v5 and 5v6 on a 9 by 6 m field, and 8v8, 11v11, 10v11 and 11v10 on a 12 by 9 m field.

Convert positions and velocities to meters and seconds before packing. If the selected team attacks toward negative world x, rotate XY positions, velocities, accelerations and robot headings by 180 degrees. Signed angular velocity is preserved by this rotation. The attacked goal is `(field_length_m/2, 0)` after rotation. Float16-round channels 0–23 and promote them back to FP32. Keep the arena channels in FP32. The same quantization is applied in the Python collector and Java packer.

| Index | Feature |
| --- | --- |
| 0–1 | Team-frame x and y divided by the corresponding field half-extent |
| 2 | Height in meters (zero for robots) |
| 3–5 | Team-frame velocity in m/s, z zero for robots |
| 6 | XY speed in m/s |
| 7–8 | XY acceleration from consecutive velocity samples divided by 0.05 s |
| 9–11 | Robot heading cosine, heading sine, angular velocity in rad/s, all zero for the ball |
| 12–14 | Ball minus entity position in team-frame meters, followed by its XY norm |
| 15–17 | Distance to attacked goal center in meters, then the normalized XY goal direction |
| 18–20 | Ball, ally and opponent indicators |
| 21–22 | Robot ball-contact flag and whether that flag is known |
| 23 | Acceleration known, false at the first sample in the window |
| 24–25 | `field_length_m / 12.0`, `field_width_m / 9.0` |

Lateral reflection negates channels `1, 4, 8, 10, 11, 13, 17` and swaps play IDs 2 and 3. The arena channels and slot masks are unchanged by reflection.

## Plays and deadline

| ID | Play | Native tactical preferences |
| --- | --- | --- |
| 0 | `native_auto` | Default offensive action and support assignment |
| 1 | `central_attack` | Central, advanced pass targets and redirector or penalty-area support |
| 2 | `left_overload` | Pass receivers and support preference for positive team-frame y |
| 3 | `right_overload` | Pass receivers and support preference for negative team-frame y |
| 4 | `press_shoot` | Viable shooting actions and aggressive marking or advanced support |
| 5 | `possession_recycle` | Ball protection, lower-risk recycling and midfield support |

Select the highest legal Q, with the lowest play ID breaking exact ties. Hold the choice through the 500 ms period. Use native play on a late result, stale input, invalid tensor, failed inference or referee restriction. The Java host packs input at the prior physics tick and uses a 5 ms deadline for inference and selection. Measure preparation, selection latency and fallbacks separately. The export qualification compares both outputs against PyTorch in FP32 under an absolute (10^{-5}) tolerance.
