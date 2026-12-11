# NeuroSight-FPGA interface specification (v1 proposal)

Everything here is implemented and tested in `crates/response` (module `tactile`); the RTL must match it.
Vectors for the testbenches: `cargo run -p neurosight-response --bin export-vectors -- fpga/vectors`.

## 1. Events

| id | event | wire name |
|---|---|---|
| 1 | Appeared | appeared |
| 2 | Left | left |
| 3 | Waving | waving |
| 4 | ReachingOut | reaching_out |
| 5 | Nodding | nodding |
| 6 | ShakingHead | shaking_head |
| 7 | LookedLeft | looked_left |
| 8 | LookedRight | looked_right |
| 9 | Happy | happy |
| 10 | Sad | sad |
| 11 | NeutralFace | neutral_face |
| 12 | Located | located |
| 13 | Angry | angry |
| 14 | Afraid | afraid |
| 15 | Surprised | surprised |
| 16 | Disgusted | disgusted |
| 17 | Contemptuous | contemptuous |

Ids 9 to 12 were added with the near / far view (the face events are near view only;
`located` is the far-view "where is the person" event). Ids 9 and 10 used to be `smiling` and
`frowning` (same ids, new meaning: happy and sad). Ids 13 to 17 were added for the other five
emotions of the FER+ model. Id 0 and ids above 17 are invalid. To change the set, edit `EVENTS` in `wire.rs` and re-export.
For the volunteer test the first five (waving, reaching out, nodding, shaking head, appeared) are enough.

## 2. UART packet (PC -> FPGA), 6 bytes

| byte | field | values |
|---|---|---|
| 0 | start | `0xA5` |
| 1 | action id | 1..=17 |
| 2 | zone | 0 left, 1 center, 2 right |
| 3 | distance | 0 near, 1 medium, 2 far |
| 4 | confidence | 0..=100 |
| 5 | checksum | XOR of bytes 1..=4 |

Baud rate is not fixed yet (115200 8N1 is enough: a packet takes about 0.5 ms).

**Decode order and error codes:** length (1), start byte (2), checksum (3), action (4), zone (5),
distance (6), confidence (7). A corrupted field therefore normally shows up as a checksum error.

**Receiver behaviour (byte stream):** while idle, any byte other than `0xA5` is ignored without an
error. After `0xA5` the receiver collects 6 bytes in total and decodes. A bad frame is dropped and the
receiver goes idle; it does not re-scan the dropped bytes. (No inter-byte timeout in v1; add one if
needed and add a vector for it.)

## 3. Pattern ROM

Key = (action, zone, distance); confidence does not select a pattern. 17 x 3 x 3 = 153 keys,
9 words per key. Word address = `(((id - 1) * 3 + zone) * 3 + distance) * 9 + word`.

* word 0: bits 31:16 duration in ms (offset of the last pulse), bits 7:0 pulse count (1..=8)
* words 1..=8: bits 31:16 pulse offset in ms, bits 15:8 motor index (0..=24), bits 7:0 PWM duty

Motor index = `row * 5 + col` of the **visual-field cell** (col 0 = wearer's left, row 0 = top).
The encoder's coil coordinates are mirrored for the TMS simulation, so they are converted back with
`retinotopy::phosphene_for_coil`. Duty = `round(intensity / 1.5 * 255)`; the RTL only reads the ROM.
Image: `pattern_rom.hex` (`$readmemh`, 1377 words).

### 3b. Face signals (events 9 to 17)

Drawn on the 5 x 5 visual field (col 0 = wearer's left, row 0 = top), centred on the face. All of
them reach column 0 or 4 on rows 0 to 2, which no head or arm event does. Offsets in ms, strengths
relative (1.5 = maximum, duty 255).

| event | shape | cells (col,row) in order | rhythm and strength |
|---|---|---|---|
| happy | "U" smile | (0,1) (1,2) (2,2) (3,2) (4,1) | 150 ms apart, 1.2 |
| sad | upside-down "U" | (0,2) (1,1) (2,1) (3,1) (4,2) | 250 ms apart, fading 1.20 to 0.60 |
| angry | "V" brows, then two stabs | (0,0) (1,1) (2,2) (3,1) (4,0) (2,2) (2,2) | 100 ms apart, then 600 and 700, all 1.5 |
| afraid | trembling | (0,1) (4,1) alternating, 8 pulses | 100 ms apart, rising 0.90 to 1.25 |
| surprised | raised brows | top row (2,0) (1,0) (3,0) (0,0) (4,0) | 100 ms apart, 1.5 then 1.3 and 1.1 |
| disgusted | queasy zigzag, out and back | (0,2) (1,1) (2,2) (3,1) (4,2) (3,1) (2,2) (1,1) | 150 ms apart, 1.1 |
| contempt | one-sided smirk (right half) | (2,2) (3,2) (4,1) (4,1) | 0, 200, 400, 800 ms; 1.10 1.10 1.20 0.80 |
| neutral | flat line | (0,1) (1,1) (2,1) (3,1) (4,1) | 150 ms apart, 1.0 |

All of them obey the limits in section 4 (at most 8 pulses, 100 ms apart, strength at most 1.5).
The table is the design; `encoder.rs` is the source of truth and the ROM image is generated from it.

## 4. Safety scheduler (integer milliseconds)

Model: `MsScheduler` in `sched.rs`, mirroring `encoder::Scheduler` in `crates/response`.
Limits from `SafetyLimits::default()`: 8 pulses per pattern, 100 ms between pulses, rest 2000 ms after
a pattern ends, 12 patterns per minute, queue of 3, entries older than 2000 ms dropped.

* push: replace a waiting entry with the same action; if the queue is full drop the oldest; append.
* poll(now), every 1 ms:
  1. drop entries with `now - queued_at > 2000` (exactly 2000 is kept)
  2. nothing if the queue is empty or `now < rest_until` (exactly `rest_until` is allowed)
  3. forget starts with `now - start >= 60000`
  4. nothing if 12 starts remain
  5. start the oldest entry; `rest_until = now + duration + 2000`
* In a run, a push at millisecond t is applied before the poll at t.

Scenarios and expected starts: `scheduler_vectors.json`.

## 4b. Near / far view and the packet

The PC decides the view (see README, Part 1 Collection). The packet does not carry it. In the far
view the distance byte holds the bucket from the estimated metres (near under 1.5 m, medium up to
3.5 m, far above) and the zone byte the left / center / right third of the image. The exact angle
and metres stay on the PC for now; a later packet version could add them.

## 5. Not covered yet

Camera pipeline (downscale, gray, frame difference, wave counter), ToF/IMU/INA219 I2C, the FPGA-only
mode that raises events without the PC, and the physical PWM / 74HC595 timing. These need their own
reference model and vectors before RTL is written.
