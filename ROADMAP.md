# Air sonar roadmap

Goal: explore direction finding, localisation, active imaging, synthetic aperture and passive radar with sound in air at hobby cost. Numbers marked **[sim]** come from `sim/` (see "Reproduce"); the assumptions behind them are at the end.

## The plan

Small steps that each work on their own and reuse the same mics, Pico and software. If a step fails its test, fix it before moving on. Costs and times are rough guesses; you already have Picos, motors, motor drivers, 40 kHz transducers and gate drivers. Drawing: `figures/setup_diagram.png`.

| Step | Build | Done when | New cost | Time |
|---|---|---|---|---|
| **0. First echo** (0-D: distance only) - done 2026-12-28, book read within 1.4 cm | phone web app (`serve_phone.py`), `sonar0d.py` | distance to a wall is right within 2 cm | - | an evening |
| **1. Mic check** | 2, then 8 MS3625 on a Pico | all 8 record cleanly and line up on a clap | EUR 25 | 1-2 weekends |
| **2. Pico echo** | add MAX98357A amp and small speaker in a closed box | step 0 repeated on the final hardware | EUR 10 | 1 weekend |
| **3. Direction finding** | 8 mics on a 3D-printed cube, 92 mm edge | a clap is located within about 2 degrees | filament | 2 weeks |
| **4. Object scanner** | turntable + 8 mics in a 50 cm column | a bottle and a box give clearly different 3D shapes | EUR 20 (second mic pack) | 3 weeks |
| **5. Room scanner** | the same column on a turning 50 cm arm | objects appear where a tape measure says they are | EUR 20 | 3-4 weeks |

Then choose: **localisation** with a second cube and coherent arrays; **ultrasound** for finer detail (ultrasonic mics and tweeter, about EUR 40); or **passive radar** (nothing new).

### Pulse
Linear chirp 2-10 kHz at constant level with 10 % fades: 5 ms for the object scanner, 10 ms for the room scanner. Hann taper in the matched filter, not in the transmitted pulse. Start with 100 ms between pings so the room rings down; a 250-ping scan then takes 25 s.

### Habits
- Always save raw recordings; better software can improve old scans.
- Record the empty scene first and subtract it.
- Do not buy ahead: PCB, FPGA and a faster microcontroller can wait.

### Step 0: how to
**With the phone alone (easiest):**
1. On the computer: `.venv/bin/python serve_phone.py`. On the phone, same Wi-Fi, open the address it prints and accept the certificate warning.
2. Lay the phone on the floor and press "Tune for this phone" once (about 2 minutes, needs a book and a tape measure). It says when to place the book at 30 and 50 cm from the microphone end, then picks speaker, volume, band and speaker-to-mic gap.
   Then point the microphone end at a target and press Measure.
3. Each measurement is saved in `recordings/`. Re-analyse with `.venv/bin/python sonar0d.py analyse recordings/<name>.wav`.

The start page is now a guided experiment with one button, controlled from the computer; the manual app described above is at `/tool.html`.

### Phone scan: first picture
`experiment.py scan --length 60 --step 2` prepares it, `serve_phone.py` shows it on the phone, `experiment.py status | goto N | note "..."` controls it, and `scan.py` calculates the picture into `scans/`. Layout for a hard 2.0 x 1.5 m space **[sim, s17, s18]**: ruler centred on the 2 m side, duvet directly behind the phone (otherwise every object gets a ghost 20 cm behind it), objects closer than the side walls (38-62 cm). 2 cm steps, placement within 2 mm: with 5 mm errors ghosts get stronger than the bottles.

**With a separate speaker:** connect a Bluetooth box to the computer, choose "another speaker" on the page, press Measure while `.venv/bin/python sonar0d.py play` is running, and set the speaker-to-mic distance. Half of any error in it goes into the result.

**Then:** check three distances against a tape measure. Then find an object using the empty-scene button (or `--empty`).

A Bluetooth box is fine as the speaker. Do not use its built-in mic, and do not pair it with the phone that records: call mode cuts the bandwidth and cancels echoes.

---

The rest of this file is the background: what is possible, design studies and options. Its phase numbers are the original ones, not the steps above.

## What is possible

| Question | Answer |
|---|---|
| Bearing accuracy, 8 mics on a 20 cm ring | About 0.4-0.9° median indoors, 1-2° at the 90th percentile. Echoes set the limit, not mic noise **[sim]** |
| Position from two arrays, 2° error each | 3 m apart: 13 cm at 2 m, 32 cm at 4 m. 1 m apart: 22 cm and 81 cm **[sim]** |
| Sonar range on a 10 cm ball | About 5-6.5 m, noise-limited best case **[sim]** |
| Image sharpness at 2 m, fixed 16-mic array | About 21 cm across **[sim]** |
| Same with a 1 m synthetic aperture | About 1 cm across, with a single mic **[sim]** |
| Depth resolution | 40 kHz transducer (2 kHz band): 6-7 cm. 20-40 kHz tweeter chirp: 0.8 cm **[sim]** |
| Passive radar off a loudspeaker | A walking person is recoverable at 35 dB below the direct sound, if you have a clean copy of what is playing **[sim]** |

Four consequences for the plan:

1. **Synthetic aperture comes before a big ultrasonic array.** One mic on a rail images about 20x sharper than 16 fixed mics, and needs no custom PCB.
2. **Start audible, then go ultrasonic.** At 40 kHz the wavelength is 8.6 mm, so mics must sit about 4.3 mm apart. Ordinary breakout boards at ~15 mm produce full-strength false directions (figure 2). Below about 8 kHz, breakouts are fine.
3. **No FPGA needed at first.** 16 PDM mics at 3.072 MHz make 49 Mbit/s, too much for full-speed USB, but one 30 ms ping is only 184 kB raw. That fits in the 520 kB RAM of an RP2350 (Pico 2): capture, then upload.
4. **Smooth surfaces act as mirrors.** Walls and tables only echo back when seen square-on; edges, corners and rough objects show up. Images will look like glints, not photos. The simulations use ideal point targets and do not show this.

## The microphone board

**Recommendation: a flat 160 mm board with 16 PDM mics in an irregular spiral, plus a connector for 4 optional mics raised 5 cm on posts.** Starting positions: `figures/spiral16_xy_mm.csv`.

### Shape (all within 160 mm, 1-8 kHz, strong room echoes) **[sim]**

| Layout | Error, source in front (median / 90th pct) | Error, any direction (90th pct) | Worst false peak at 40 kHz |
|---|---|---|---|
| Line, 16 | 35° / 98°: cannot separate left-right from up-down | 120° | total |
| Ring, 8 | 0.6° / 1.8° | 97° | -0.3 dB |
| Ring, 16 | 0.5° / 1.4° | 103° | -1.3 dB |
| 4x4 grid | 0.6° / 2.0° | 99° | 0 dB |
| **Spiral, 16** | 0.6° / 2.0° | 108° | **-4.0 dB** |
| Cube, 8 | 0.5° / 0.9° | 0.9° | not computed |
| **Spiral 16 + 4 raised** | 0.5° / 0.9° | **0.8°** | not computed |

- Any flat board confuses front with back, hence the large "any direction" errors. Raising a few mics fixes it.
- For bearings alone, the ring is as good as the spiral. The spiral wins on ultrasound, where regular layouts produce false directions nearly as strong as the real one.
- A cube is excellent for all-round bearings but awkward to build, and too sparse for imaging.
- A line is only right for a dedicated flat-slice scanner, or as the moving axis of a synthetic aperture.
- False peaks are worst case: single frequency, steered up to 30°. Wideband chirps smear them out. At -4 dB, 16 mics still make a poor stand-alone 40 kHz camera; pair them with the rail.

### Size and count (flat spiral, 90th-percentile error) **[sim]**

| Mics | 60 mm | 100 mm | 160 mm | 240 mm | False peak at 40 kHz |
|---|---|---|---|---|---|
| 8 | 18° | 5.8° | 4.2° | 1.7° | about -1.5 dB |
| 16 | 16° | 7.2° | **2.0°** | 1.9° | about -4 to -5.5 dB |
| 32 | 17° | 6.9° | 2.2° | 1.0° | about -6.5 to -8 dB |

Size buys accuracy; count buys clean images. 160 mm with 16 mics is the sweet spot.

### Frequency range (16 mics, 160 mm) **[sim]**

| Band | 90th-pct error | Use |
|---|---|---|
| 0.3-3 kHz | 12° | avoid for bearings: wavelength too long for this board |
| **1-8 kHz** | 2.0° | voices, claps, localisation, first sonar tests |
| 4-16 kHz | 0.7° | acoustic camera, sharper audible sonar |
| **20-40 kHz** | 0.2° (ideal mic positions) | quiet sonar, synthetic aperture |
| 20-80 kHz | - | bats; receive only |

Target **1-40 kHz, with receive up to 80 kHz**. One mic type covers it: the SPH0641LU4H-1 runs from a 1.024-2.475 MHz clock for audio and 3.072-4.8 MHz for ultrasound. Datasheet: do not power up or wake directly into ultrasonic mode; start at the audio clock, then switch.

### Alternative: mics on a 3D-printed frame **[sim]**

16 mics within a 160 mm sphere, 90th-percentile error at 1-8 kHz:

| Structure | Front | Any direction | Worst false peak at 40 kHz (front, aimed within 30°) |
|---|---|---|---|
| Flat spiral | 2.3° | 101° | **-3.7 dB** |
| Dome, 5 cm high | 1.1° | 1.1° | -1.8 dB |
| Sphere | 0.6° | 0.6° | -1.8 dB |
| Irregular 3D frame | 0.7° | 0.7° | -1.9 dB |

**Use a printed frame for bearings and localisation, a flat PCB for ultrasonic imaging.** Eight mics on the corners of a 92 mm cube already give 0.9° in every direction.

- Print tolerance is fine: 0.5 mm position error changes 0.71° to 0.78° at 1-8 kHz. At 40 kHz it costs 0.6 dB, 1 mm costs 2.3 dB.
- Keep the frame open and thin. A solid body casts sound shadows, which this simulation does not include.
- Wiring is the weak spot. Keep leads short, run a ground beside every clock line, and buffer the clock. Fast ultrasonic clocks over loose wires are risky; audio clocks are much easier.
- Mount mics rigidly, ports facing outwards and unobstructed.

### Board design notes
- **Separate mic board and processor board**, joined by a connector, so a Pico 2 can later be swapped for an FPGA.
- Two mics share each data line: 8 lines for 16 mics, 10 with the raised ones.
- The clock is the hard part: at most 3 ns edges and 48-52 % duty in ultrasonic mode. Use a clock buffer with several short branches and series resistors, not one long trace.
- Bottom-port mics listen through a hole in the board. Follow the datasheet footprint, keep solder paste and cleaning fluid out of the port, and decouple each mic.
- Add mounting holes, a centre hole for a camera or transducer, and a temperature sensor.
- **USB limit:** 16 channels at 48 kHz/16 bit are 12.3 Mbit/s, more than the Pico 2's full-speed USB. Stream 8 channels at 48 kHz or 16 at 24 kHz, or capture bursts. Continuous 16-channel ultrasound needs high-speed USB or an FPGA.
- PCB placement is far better than the 1 mm needed for audible work.
- **Before ordering:** the mic is now sold under the Syntiant name; a DigiKey listing showed about 52,000 in stock, but check again. Test two mics with the Pico at both clock rates.

## Background: the original phases

Each phase has a test that decides whether to move on. Durations are rough guesses for spare-time work.

### 0. Laptop sonar (a weekend)
Laptop or USB audio interface, one speaker, one mic. Play a 2-10 kHz chirp, cross-correlate, plot echoes against distance.
- **Done when:** a wall's measured distance matches a tape measure within 2 cm, including the air-temperature correction (0.17 % per °C).
- **Teaches:** matched filtering, and latency calibration using the direct speaker-to-mic sound.

### 1. Direction finding (3-5 weeks)
Prototype: 8 I2S mics (e.g. ICS-43434 breakouts) on a 3D-printed open cube frame, 92 mm between neighbouring corners (or a flat 20 cm ring if height does not matter), two per data line, one shared clock, RP2350 reading 4 data lines via PIO, USB to PC. The 16-mic PCB can wait until ultrasonic imaging needs it. Processing on the PC: GCC-PHAT / SRP-PHAT, already in `sim/s2_direction_finding.py`.
- Place mics to within 1 mm (costs 0.3° **[sim]**; 3 mm costs 0.8°).
- **Done when:** median error is below 2° at 2 m in your room, over 12 or more known angles.
- **Shortcut:** a ready-made USB mic array skips the electronics.
- The ESP32-S3 also works for 8 *PDM* mics (4 data lines x 2). Its TDM mode only allows 8 slots at 16 bit or 4 at 32 bit.

### 2. Localisation (2-3 weeks)
A second identical array (print and wire a second frame), about 3 m away. Intersect the bearings, then add a Kalman filter for moving sources.
- Bearings need only loose synchronisation. Combining raw signals between arrays is sharper but needs a shared clock: 50 µs of offset is already 1.7 cm.
- Array *orientation* error counts fully as bearing error. Calibrate it with a clicker at a few known points.
- **Done when:** error is below 20 cm at 2 m with a 3 m baseline.

### 3. Active sonar (3-4 weeks)
Add a speaker to the phase 1 array: audible chirps, range-bearing maps, moving-target detection by subtracting consecutive pings. Then one 40 kHz transducer and one ultrasonic mic (e.g. SPH0641LU4H-1, PDM).
- Measure the ultrasonic noise floor here. It is the least certain input to the range figures.
- **Done when:** a 10 cm ball is detected at 3 m and followed while it moves.

### 4. Synthetic aperture (4-6 weeks) - the highlight
One speaker and one mic on a 1 m stepper or 3D-printer-style rail, in stop-and-go mode: about 3 mm steps, roughly 330 pings. Backprojection is in `sim/s4_imaging_sas.py`.
- Start at 8 kHz, then 20 kHz, then 40 kHz. Loss at 1 mm rms position error is 0.4, 2.3 and 8.8 dB **[sim]**; at 40 kHz aim for 0.3 mm or better.
- Avoid draughts and heaters. At 40 kHz a slow 1 °C wander during the scan costs about 6 dB, 0.3 °C about 1 dB **[sim]**. A steady drift only shifts the image slightly.
- **Done when:** two rods 5 cm apart at 2 m are separated.
- **Start with audible parts:** in a simulated scene with solid objects (`figures/10_realistic_scene.png`), an ordinary mic and small speaker (2-10 kHz) on the rail separate two rods 5 cm apart at 1.35 m and show a box, bottle and chair legs. A 20-40 kHz tweeter sharpens this; the 40 kHz transducer alone smears depth. **[sim]**
- **Spinning arm instead of a rail** (1 m across, 2-10 kHz, 3D scene, `figures/11_spinning_arm.png`) **[sim]**. "Floor leak" is how strongly a ball on the floor shows up in an image at sensor height:

  | Scan | Floor leak | Rods 5 cm apart | Image |
  |---|---|---|---|
  | Rail, speaker + mic | -0.5 dB | separated | sharp, no height information |
  | Radar sweep (arm horizontal), speaker + mic at tip | -8 dB | separated | like the rail, but can look all around |
  | Clock (arm facing the scene), 1 mic at tip | -20 to -23 dB | no | poor, objects nearly vanish |
  | **Clock, speaker at hub, 8 mics along the arm** | **-35 dB** | barely | softer, cleanest, allows 3D |

  **Better still: turn about a vertical axis with the 8 mics as a vertical 50 cm column on the arm tip**, speaker beside the column (`figures/12_vertical_axis.png`) **[sim]**. Ball size in the image at 2 m:

  | Scan | Floor leak | Width | Height |
  |---|---|---|---|
  | Clock, 8 mics along the arm | -35 dB | 16 cm | 16 cm |
  | Vertical axis, 8 mics along the arm | -10 dB | 14 cm | about 1 m (no real height) |
  | **Vertical axis, column on 50 cm arm** | -27 dB | **6 cm** | 16 cm |
  | Vertical axis, column on 25 cm arm | -24 dB | 10 cm | 18 cm |

  The same column, standing still in front of a turntable, is the object scanner. See `figures/setup_diagram.png`.

  **In a hard closed room** (4 x 4.3 x 2.5 m, `figures/13_hard_room.png`) **[sim]**, average clutter relative to the strongest object:

  | Scan | Back wall only | Hard room | Empty room subtracted | Plus rug |
  |---|---|---|---|---|
  | Rail | -39 dB | -23 dB, with false objects | -33 dB, ghosts remain | -37 dB |
  | Clock arm, 8 mics | -31 dB | -25 dB | -31 dB | -31 dB |
  | Turning column, 8 mics | -28 dB | -25 dB | -33 dB | -33 dB |

  Always record the empty room and subtract it (assumes 0.3 mm repeatability and 0.1 C change). The figures in the earlier tables have no floor or ceiling.

  Tip position must be known to about 1 mm, i.e. 0.1° on a 50 cm arm. Allow about 100 ms per ping in an echoey room, so 125 pings take about 13 s. Turn once and back to avoid a slip ring.
- **Extensions:** autofocus, a second axis for 3D, a hand-moved or cart-mounted sonar.

### 5. Passive radar (4-6 weeks)
Reuses phase 1 hardware. The source is a loudspeaker playing music; the reference is its digital feed, or a mic placed right next to it.
- Steps: cancel direct sound and static echoes, then search over delay and speed.
- **This differs from radio:** targets move at a noticeable fraction of the wave speed. With 8.5 kHz bandwidth, a 1.5 m/s path change leaves its 4 cm range cell in 27 ms. The usual FFT-Doppler shortcut therefore breaks down for longer frames, and the reference must be time-stretched for each candidate speed (done in `sim/s5_passive_radar.py`).
- **Done when:** a walking person is tracked while music plays.
- **Stretch:** truly uncontrolled sources such as traffic or a fan, where the array itself must extract the reference by beamforming. Much harder.

### 6. Optional: real-time ultrasonic camera
A second PCB with 32-64 PDM mics, dense (about 4 mm pitch) or a larger spiral. This is where an FPGA becomes useful. The University of Antwerp's HiRIS shows the class of design: 1024 of the same Knowles mics at 3.9 mm pitch, built from 33 microcontrollers and no FPGA.

## Cost estimate (original phases)

Rough euros, excluding shipping, tools and a 3D printer. Looked-up prices are listed below; everything else is a guess.

| Step | Cost |
|---|---|
| 0 Laptop sonar | 0-20 |
| 1 First 8-mic frame | 45-75 |
| 2 Second frame | 45-75 |
| 3 Speaker, amp, 40 kHz transducers, ultrasonic mics | 40-60 |
| 4 1 m motorised rail | 60-120 |
| 5 Passive radar | 0-10 |
| **Total without PCB** | **about 190-360** |
| Two assembled 16-mic PCBs with controllers | 180-240 |
| **Total with PCBs** | **about 370-600** |

Looked up (undated listings): ultrasonic mic chip $2.81 each at 10; its breakout $8 each at 10; ICS-43434 breakout $6.45-8.95; INMP441 module EUR 3.10 (cheaper I2S option). PCB assembly is the least certain item; get a real quote.

## Side projects

Feasibility here is judgement, not simulation.

| Project | Needs | Fits after |
|---|---|---|
| **Breathing / gesture sensor:** 40 kHz echo phase turns a full cycle per 4.3 mm of motion | 1 transducer, 1 ultrasonic mic | 0 |
| **Acoustic camera:** sound heatmap over a webcam image | 16-mic board, webcam | 1 |
| **Steerable "zoom" microphone** | 1 array | 1 |
| **Who-said-what transcript** (get consent before recording) | 1 array, speech recogniser | 1 |
| **Bird logger:** species plus bearing, e.g. with BirdNET | 1 array outdoors | 1 |
| **Drone, aircraft, vehicle tracking** by bearing and Doppler | 1 array outdoors | 1 |
| **Lightning ranging:** flash-to-thunder delay plus bearing | 1 array, light sensor | 1 |
| **Gas leak finder** | 16-mic board, ultrasonic mode | 1 |
| **Bat tracker:** 3D flight paths and call rate; seasonal | 2 boards, ultrasonic mode, synced clocks | 2 |
| **3D sound tracking** (bee, ball, person) | 2 arrays | 2 |
| **Tap interface** on a table or wall | 2 arrays or contact mics | 2 |
| **Indoor positioning** for a robot with a beeper | 2 arrays; also helps free-hand synthetic aperture | 2 |
| **Wind and temperature sensing** from two-way travel time | 2 stations with speakers | 3 |
| **Room mapping** from a clap or chirp | 1 array, speaker | 3 |
| **Seeing around corners** using a wall as a mirror | 1 array, speaker | 3 |
| **Acoustic levitation / focused beam** | separate transmitter array | any time |

Suggested order: breathing sensor, acoustic camera, bat tracker.

## Decisions and risks

- **Band vs transducer:** 40 kHz transducers are loud but narrowband (poor depth resolution). Tweeters are broadband but quieter, and their output above 20 kHz varies; measure before relying on one.
- **Room echoes** limit phases 1-3. Test outdoors or near soft furnishings first, to separate bugs from physics.
- **Safety:** a 40 kHz transducer reaches about 120 dB at 30 cm. Use short pulses, keep ears away, and remember that pets hear it.

## Assumptions

- Ultrasonic mic noise 0 dB SPL/√Hz: my estimate, about 12 dB worse than the audio-band datasheet value implies. 10 dB more noise cuts the ball range from 6.5 to 4.7 m (transducer) and 4.9 to 3.3 m (tweeter).
- Tweeter 90 dB and audible speaker 85 dB at 1 m, person target strength -15 dB: estimates.
- Transducer 2 kHz bandwidth: typical for this type, not taken from a datasheet.
- Range figures ignore echo clutter, transducer beam loss and other noise in the room. Expect less in practice.
- The passive radar echo level (-35 dB) and reference quality (40 dB) are assumed, and speaker distortion is not modelled.

- Layout simulations assume echoes as strong as the direct sound, arriving from all sides, and ignore the board's own sound shadow, which in practice helps a little with front/back at high frequencies.

## Reproduce

```sh
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
for s in sim/s[0-9]*_*.py; do .venv/bin/python $s; done   # figures land in figures/
```

| Script | Figure |
|---|---|
| `s1_link_budget.py` | `1_link_budget.png` |
| `s2_direction_finding.py` | `2_direction_finding.png` |
| `s3_localisation.py` | `3_localisation.png` |
| `s4_imaging_sas.py` | `4_imaging.png`, `4b_sas_tolerance.png` |
| `s5_passive_radar.py` | `5_passive_radar.png` |
| `s6_array_layout.py` | `6_array_layout.png`, `spiral16_xy_mm.csv` |
| `s7_size_count_band.py` | `7_size_count_band.png` |
| `s8_3d_structure.py` | `frame16_xyz_mm.csv` (irregular 3D frame) |
| `s9_coherent_arrays.py` | text output: arrays with shared timing |
| `s10_realistic_scene.py` | `10_realistic_scene.png` |
| `s11_spinning_arm.py` | `11_spinning_arm.png` |
| `s12_vertical_axis.py` | `12_vertical_axis.png` |
| `s13_hard_room.py` | `13_hard_room.png` |

## Sources

- [SPH0641LU4H-1 datasheet](https://akizukidenshi.com/goodsaffix/SPH0641LU4H-1.PDF): ultrasonic mode at 3.072-4.8 MHz clock, 64.3 dB(A) SNR, 120 dB SPL overload
- [Murata MA40S4S datasheet](https://www.farnell.com/datasheets/2626633.pdf): 40 kHz, 120 dB, 80° beam
- [ESP32-S3 I2S documentation](https://docs.espressif.com/projects/esp-idf/en/v6.0.3/esp32s3/api-reference/peripherals/i2s.html): PDM and TDM channel limits
- [HiRIS, 1024-mic in-air sonar](https://arxiv.org/abs/2402.13110)
- [Near-ultrasonic SNR of MEMS microphones](https://reposit.haw-hamburg.de/bitstream/20.500.12738/13691/1/sensors-23-02774.pdf)
