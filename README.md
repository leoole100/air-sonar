# Air sonar

Experiments with sonar in air at hobby cost: distance, imaging and mapping a room with **nothing but a phone**, plus simulations for a microphone array.

![Probability map of a room, made with the sound of a phone](docs/room_map.png)

The phone plays a 20 ms chirp (2-13 kHz) ten times a second and records the echoes while you walk around. The camera pictures give the path of the phone. The blue map comes from the sound; the camera points (orange) are only for checking.

**Contents:** [1 Distance](#1-distance) · [2 A picture in 2D](#2-a-picture-in-2d) · [3 A map of the room](#3-a-map-of-the-room) · [4 Simulations](#4-simulations) · [Set up](#set-up) · [Make a 2D picture](#make-a-2d-picture) · [Map a room](#map-a-room) · [Files](#files)

## 1 Distance
One chirp, one echo, one number. The time between the direct sound and the echo gives the distance; a book was found within 1.4 cm. The raw recording shows why processing is needed: the echo of the book is hidden under the sound going straight from speaker to microphone.

![Recorded chirps of the phone](figures/14_recorded_signals.png)

## 2 A picture in 2D
The phone lies on the floor and is moved along a straight line, 39 stops, 2 cm apart. One recording only tells *how far* something is, so it could be anywhere on an arc (left). Added up as waves, the arcs cancel out everywhere except at the real objects (right). This is a **synthetic aperture**: one phone acts like a 76 cm wide array.

![The picture builds up with every phone position](docs/scan_2d_buildup.gif)

On the left the raw echoes, on the right the finished picture. The curves on the left are typical: an object is closest when the phone is right in front of it.

![Echoes and focused picture](docs/scan_2d.png)

The same recordings with six methods. Using only the loudness leaves arcs, adding up waves (backprojection) gives a clear picture, and CLEAN also removes most of the side effects. Strict coherence weighting loses the flat object.

![Six methods on the real scan](docs/scan_2d_methods.png)

<details><summary>Check: the same six methods on a simulated scene with known objects</summary>

![Six methods on a simulated scan](docs/scan_2d_methods_simulated.png)
</details>

The positions of the objects were not measured with a ruler, so the accuracy of the 2D picture is not known.

## 3 A map of the room
Now the phone is carried freely through the room. The picture at the top shows the result of two walks: floor, ceiling, both end walls and a shelf, each place with a probability.

1. **Echoes to directions** (`surfels.py`): when the phone moves, the distance of an echo changes. This is done with neighbourhoods of phone positions of three sizes, small ones for objects and large ones for walls. How it changes in each direction of movement tells where the reflecting spot is (range points migration). Echoes from the hand or body move along with the phone and fit no direction.
2. **Agreement** (`dense.py`): every echo keeps up to four possible directions. Echoes from other phone positions on the same piece of surface decide between them.
3. **Probability** (`probability.py`): the same calculation with the sound shifted against the path shows how much evidence arises by chance. P = 1 - chance / found, tested with shifts that were not used for the calibration.

Limits: smooth surfaces only show up where the phone was directly opposite them, details are 10-25 cm in size, and edges between walls, floor and ceiling echo back and are drawn as tilted patches. White in the map means "no evidence", not "empty". The settings were tuned on the same two recordings, against wrong timings. That gives many more places than chance, but the comparison with the camera did not clearly improve, and nothing has been checked with a tape measure. Tested in one room.

## 4 Simulations
Made to plan a microphone array. None of this is built yet; [ROADMAP.md](ROADMAP.md) has the numbers, assumptions and parts.

| | |
|---|---|
| **Planned scanners:** 8 microphones with a turntable or a turning arm<br>![](figures/setup_diagram.png) | **Finding sounds in 3D** with two tetrahedra of 4 microphones: two of three sources found<br>![](docs/sound_sources_3d.png) |
| **Direction finding:** echoes limit it more than noise<br>![](figures/2_direction_finding.png) | **Passive radar:** a walking person, found with music from a loudspeaker<br>![](figures/5_passive_radar.png) |
| **Scanning in a hard room:** subtracting the empty room helps<br>![](figures/13_hard_room.png) | **Realistic scene:** what real setups would see<br>![](figures/10_realistic_scene.png) |

<details><summary>More simulations</summary>

| | |
|---|---|
| Range of an active sonar<br>![](figures/1_link_budget.png) | Position from two arrays<br>![](figures/3_localisation.png) |
| Real and synthetic aperture<br>![](figures/4_imaging.png) | How precise must the path be?<br>![](figures/4b_sas_tolerance.png) |
| Microphone layouts<br>![](figures/6_array_layout.png) | Size, number of microphones, band<br>![](figures/7_size_count_band.png) |
| Spinning arm<br>![](figures/11_spinning_arm.png) | Vertical axis<br>![](figures/12_vertical_axis.png) |
| Planning the phone scan<br>![](figures/15_phone_scan.png) | Expected phone scan<br>![](figures/16_expected_scan.png) |
| Phone scan in a hard box<br>![](figures/17_hard_box.png) | Choosing the scene<br>![](figures/18_scene_choice.png) |
</details>

## Set up
```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python serve_phone.py
```
Open the printed address on the phone (same Wi-Fi) and accept the certificate warning. Everyone on that network can reach the page while it runs. Recordings stay on your computer. `openssl` must be installed.

## Make a 2D picture
1. Start a free scan: `.venv/bin/python experiment.py free --count 39 --step 2` (39 stops, 2 cm apart). This replaces the experiment that is currently shown on the phone.
2. Open the server's address on the phone, lay the phone on the floor along a ruler and follow the page. Press *next* at every stop.
3. `.venv/bin/python scan.py` turns the newest scan into a picture in `scans/`.

Stops 2 cm apart or closer keep false copies of the objects away. Objects 30-150 cm away work well.

## Map a room
1. On the phone, open `/record.html` and record a walk of about 60-100 s. Move slowly, change height and direction a lot, and stay 40-80 cm from the things you want to see.
2. Find the path of the phone and align it with the sound, for every recording:
   ```
   .venv/bin/python dataset.py list
   .venv/bin/python mapping/path3d.py <id>        # structure from motion, 5-15 min
   .venv/bin/python mapping/align.py <id>
   ```
3. From the second recording on, place it in the frame of the first:
   ```
   .venv/bin/python mapping/link.py <first id> <id>
   ```
4. Make the map (about 15 min for two recordings) and compare it with the camera:
   ```
   .venv/bin/python mapping/make_map.py myroom <first id> <id> ...
   .venv/bin/python mapping/check_camera.py myroom
   ```
   Open `datasets/myroom/camera_room.html` for the 3D view.

If the camera path jumps (check `link.py`: few details agree, or things appear twice), `relocate.py` and `fix_path.py` repair a stretch with the help of another recording. `fix_path.py` expects the original `scene.npz` saved as `scene_bent.npz`.

## Files
| | |
|---|---|
| `serve_phone.py`, `webapp/`, `experiment.py` | phone pages and the server that collects recordings |
| `sonar0d.py`, `scan.py`, `dataset.py` | distance, scan along a line, handheld recordings |
| `mapping/` | room map from handheld recordings |
| `sim/`, `figures/` | simulations and their pictures: arrays, imaging, passive radar, scan methods |
| `ROADMAP.md` | plan, parts and simulation results |

`sim/s19` to `s23` need the recordings of the phone scan, which are not in this repository.
