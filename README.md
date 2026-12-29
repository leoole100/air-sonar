# Air sonar

Experiments with sonar in air at hobby cost: distance, imaging and mapping a room with **nothing but a phone**, plus simulations for a microphone array.

![Probability map of a room, made with the sound of a phone](docs/room_map.png)

The phone plays a 20 ms chirp (2-13 kHz) ten times a second and records the echoes while you walk around. The camera pictures give the path of the phone. The blue map comes from the sound; the camera points (orange) are only for checking.

## What works
- **Distance:** a book was found within 1.4 cm (`sonar0d.py`).
- **Imaging:** a synthetic-aperture picture from 39 phone positions on the floor (`scan.py`).
- **Room map:** floor, ceiling, both end walls and a shelf from two walks with the phone, each place with a probability (`mapping/`).

Limits: smooth surfaces only show up where the phone was directly opposite them, details are 10-25 cm in size, and corners give slanted ghost surfaces. White in the map means "no evidence", not "empty". Tested in one room.

## Set up
```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python serve_phone.py
```
Open the printed address on the phone (same Wi-Fi) and accept the certificate warning. Everyone on that network can reach the page while it runs. Recordings stay on your computer. `openssl` must be installed.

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
4. Make the map (about 3 min for two recordings) and compare it with the camera:
   ```
   .venv/bin/python mapping/make_map.py myroom <first id> <id> ...
   .venv/bin/python mapping/check_camera.py myroom
   ```
   Open `datasets/myroom/camera_room.html` for the 3D view.

If the camera path jumps (check `link.py`: few details agree, or things appear twice), `relocate.py` and `fix_path.py` repair a stretch with the help of another recording. `fix_path.py` expects the original `scene.npz` saved as `scene_bent.npz`.

## How the map is made
1. **Echoes to directions** (`surfels.py`): when the phone moves, the distance of an echo changes. How it changes in each direction of movement tells where the reflecting spot is (range points migration). Echoes from the hand or body move along with the phone and fit no direction.
2. **Agreement** (`dense.py`): every echo keeps up to four possible directions. Echoes from other phone positions on the same piece of surface decide between them.
3. **Probability** (`probability.py`): the same calculation with the sound shifted against the path shows how much evidence arises by chance. P = 1 - chance / found, tested with shifts that were not used for the calibration.

## Files
| | |
|---|---|
| `serve_phone.py`, `webapp/`, `experiment.py` | phone pages and the server that collects recordings |
| `sonar0d.py`, `scan.py`, `dataset.py` | distance, scan along a line, handheld recordings |
| `mapping/` | room map from handheld recordings |
| `sim/`, `figures/` | simulations and their pictures: arrays, imaging, passive radar, scan methods |
| `ROADMAP.md` | plan, parts and simulation results |

`sim/s19` to `s23` need the recordings of the phone scan, which are not in this repository.
