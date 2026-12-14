# Live map

The live map shows a run on a map: the target points, the Street View stations the run chose, its decisions as they are
taken, and the orthophoto of each building with its layers. It is a small local web server (Python standard library) and
one page; the page loads Leaflet and the map tiles from the same addresses as `report/web_map.py`. Run the commands from
inside the `ofs3` folder of the clone, as the README says.

## Two commands

Show a finished run in one step. After the install:

    ofs3-map --run <run folder>

This replays the run, with no wait, into `<run folder>_map` (`--out` names another folder; a folder that already holds
a map is served as it is), serves it on 127.0.0.1 and opens `http://ofs3.localhost:8765/`. Browsers resolve every
`*.localhost` name to the loopback address themselves (RFC 6761, section 6.3), so the name needs no hosts file entry;
`http://127.0.0.1:8765/` is printed as well, for a browser that does not. `--no-browser` only prints the address.
The default port is 8765; when it is busy the next free one is used and the address is printed (`--port` sets the first
port tried).

The two steps also run apart. `replay` writes the map folder from a finished run (`--speed` is the number of decisions
per second, `0` for no wait); `serve` serves it:

    python -m ofs3.live_map replay --run <run folder> --out <new map folder> --speed 2
    python -m ofs3.live_map serve --out <map folder>

`replay` needs a new folder: it refuses one that already holds events. Add `?end=1` to the address to draw the final
state at once, and `?layer=aerial` to start on the aerial background.

To stop a map server that a run left running:

    ofs3-map --stop --run <run folder>

(`--out <map folder>` when the folder is not `<run folder>_map`).

The server answers only requests addressed to `127.0.0.1:<port>`, `localhost:<port>` or `ofs3.localhost:<port>`. A request
with another Host, from another page (Origin), or embedded by another page gets 403, so a page open in the same browser
can neither write `targets.csv` nor read the run. Port 80 is not supported: browsers leave `:80` out of the Host header, so
every request would be refused.

Tests: `python -B -m pytest tests/test_live_map.py -q -p no:cacheprovider`.

## The map that opens with every run

`python -m ofs3.run ...` with `--owned`, `--owned-data` (street runs) or `--buy` and an `--out` folder opens its map by itself. The run
writes the events of its map folder `<out>_map` (`_map_2`, `_map_3`... when that folder already holds events) and starts the
map server as a process of its own, on the first free port, when it first composes (`run_owned` or `run_paid`). The run never
serves, never waits for the server, and returns its own exit code at the end, whatever the terminal is (a console, a script, a
pipe). The server writes `<map>/server.json` (`pid`, `port`), opens the browser once, writes its log to `<map>/server.log`, and keeps serving
after the run. It stops by itself 30 minutes (`config.LIVE_MAP_IDLE_STOP_S`) after the run has ended and no request has come (a
run started from the page counts as activity), or on `ofs3-map --stop --run <out>`. A second start for a folder whose server is
alive reuses it.

The line the run prints when the map opens gives both addresses; at the end it prints how to show the map again
(`ofs3-map --run <out>`) and how to stop it. `--no-map` turns the map off. A run that composes nothing (the free survey)
opens no map; neither does a usage error or a missing key. `--workers` is kept. The server is given the run's `--owned` and
`--data-dir` (or `--owned-data`), so the Run button of the page works on the same frames. A `--buy` run is shown too: the map
opens when the run first calls `run_paid`, after the paid survey and the model load, and a purchase from the page still needs
its quote and an explicit confirmation.

By default the map is real time and shows results, decisions and the chosen stations. The film of the frames (each frame, its
segmentation, the building separation, the views warped to the wall) is off, because it writes small pictures for every
frame, about 30 pictures per building; `--map-film` (of `ofs3.run`, also taken by `follow`) turns it on, and with it off the page says so where the film would be.

The map never fails a run. The part of the observer that runs after each original call is guarded: an error in it prints one
`[FALLBACK ALERT] live map: <wrapper>: <ErrorType>` and turns the map off for the rest of the run, and the run goes on. A port
or an observer that cannot start gives the same alert. The seconds the map spends on the run's thread are written in the
`run_end` event (`observer_cost_s`).

### How the map process runs

The server and the observer are built so that the run never waits for the map and the map never fails a run.

* **A process of its own.** The server is detached from the run (Windows `CREATE_NEW_PROCESS_GROUP | DETACHED_PROCESS`, POSIX a
  new session) and its output goes to `<map>/server.log`, with no pipe. It is started when the run first calls `run_owned` or
  `run_paid`. The run never sleeps for it. At the end of the run the writer is given 30 s to empty its queue, and the run exits
  with its own exit code, whatever the terminal is (a console, a script, a pipe or CI).
* **What the run prints.** «the map keeps running after the run; it stops after 30 min idle». The browser is opened by the server
  process, not by the run.
* **Reuse.** `<map>/server.json` holds the pid and the port. Both are checked before a server is reused, so a server is never
  doubled.
* **Runs started from the page** (Run, Buy) are detached the same way, with their output in `child_<n>.log` of their folder, so a
  paid run never dies with the map. The server counts a run of the page as activity and does not stop while one runs. The
  processes the server starts itself (the estimates, a followed run, a paid run) carry `--no-map` and `--no-save`.
* **Several cases.** The user's `--workers` is kept, so the cases of a batch interleave on the page.
* **A `--buy` run** is followed too. Its map opens after the paid survey and the model load, when `run_paid` is reached, so a street
  or area survey bought before that is not on the map. The Run and Buy buttons of the page are what they were: a purchase from the
  page still needs its quote and «Yes». The free survey that buys nothing (no `--owned`, no `--buy`) has no run to follow and
  opens no map. The map opens when the run starts, after its command line and its key have passed: a usage error opens no tab.
* **The observer never fails a run.** A case end whose files cannot be read is written as one `case_end` event with an `error`
  field, and the writer goes on. `observer_cost_s` includes `start_server`, the start of the server process.
* **No side effect on import.** The server module sets no environment variable when it is imported, so a run with the map and a run
  with `--no-map` see the same environment.
* **The disk.** The observer never writes to the disk on the run's own threads: it puts what it records on a queue, and one
  thread of its own writes it, so the run does not wait for the disk. A picture that finds the queue full (64 waiting) is dropped,
  never waited for, and counted (`observer_dropped_pictures` in `run_end`, one `[FALLBACK ALERT]`).

### Performance

Measured on one stored Paris case as a user runs it (`python -m ofs3.run`, the map server a process of its own), three
alternated runs each, orthophoto identical in all nine: median wall time without the map (`--no-map`) 81.6 s, with the map
(film off) 80.5 s, with `--map-film` 81.0 s; the spread between repeats (76 to 92 s) is larger than any difference between
the modes. Observer cost on the run's thread 0.000 s (map) and 0.04 to 0.05 s (film), measured 2026-12-08. Before the writer
thread existed, on a saturated USB disk, the plain runs took 119 to 442 s and the observed runs 707 to 1067 s, which is why the
writes are queued.

## Follow a run while it works

    python -m ofs3.live_map follow --map <new map folder> -- --owned <frames index> --out <run folder> -- "<lat,lon>"

`follow` runs `ofs3.run` on frames already owned and serves the map while it works (`--no-serve` writes the map only). It
changes no pipeline file: for the length of the run it records what the run does and returns every result unchanged. It runs
one case at a time (`--workers 1`), refuses the purchase flag, a run without `--owned` and a map folder that already holds
events. `follow` never buys (the map a plain `ofs3.run` opens does follow a `--buy` run, as the observer only records). When
the map is served later with `serve`, the panorama positions need `OFS3_GSV_API_KEY` in the environment (free metadata calls,
held in memory only). Each recorded step is an event:

| event | when | on the map | in the right panel (film) |
|---|---|---|---|
| `query` | each metadata query of the walk | the circle searched (centre, radius), red dashed when no panorama answered | count of queries |
| `pool` | the candidate panoramas along the street | chosen stations in their role colour, the others hollow | table: role or «not chosen», metres along the street, capture date |
| `stations` | the stations, heading and tilts read | | heading, frames to read |
| `frame` | each owned frame read by the models | | the frame, served from where it was bought (`/frame`) |
| `mask` | the segmentation of that frame | | the mask in the Cityscapes colours, target building outlined; on the main views the wall foot and wall top of the grid as dashed lines |
| `separation` | the building separation of that frame | | one colour per building at 45 % opacity, the target filled bordeaux at 55 % and outlined, laid by the page on the frame (no Street View pixel is written to disk) |
| `register` | each composition pass, before the warps | | table per neighbour: registered or not, matches kept, wall distance of its fit; then the wall distance and the scale used |
| `warp` | each view warped to the facade plane | | the warped view |
| `merge` | the views merged | | the mosaic and the map of which view gives each pixel |

`frame`, `mask`, `separation`, `warp` and `merge` are recorded with `--map-film`. On the map, each final station of a followed
case gets a dashed ray along the heading of its frames and the triangle of the frame's horizontal field of view.

The film also draws the decisions the run notes: per view a «View check» card (the classifier probability as a bar against its
threshold, the three probabilities of the view rule against their thresholds with the verdict, the obstacle share of the three
height bands, the top check drawn as bars and chips, and the likely cause of a rejection), the wall and grid sentence, the reason of a second or third composition pass, and the grade at
the end. Masks, separations, warps and merges are written as small pictures (480 px wide) in `<map>/cases/<case>/film/`; frames
are never copied, and the map resolves panorama positions in memory (`/stations`); they are on disk only in the frame sidecars, `network.json` and `owned_index.json`. The slider
replays the film: the panel shows what had happened at that event. A run made without `follow` and replayed with `replay` shows
results and decisions; the film exists for followed runs made with `--map-film`.

## The page

* The page reads one file, `events.jsonl`, by byte offset every second, through `/events?from=N` (whole lines only). A failed
  poll shows a grey dot.
* `case_start`: the target point, labelled beside it, and the right panel shows the running case: name, input point, steps so
  far, newest step. Each decision is a row on the timeline (newest on top, last 500 rows kept).
* `case_end`: the stations (composed or left out), the cones of the wall each station owns, the wall segment coloured by
  grade, the orthophoto and the stations list in the right panel.
* `/progress` serves `progress.json`, written after each case.
* The page only reads run folders; the only files it writes are in its own output folder.

### Layers over the orthophoto

Each orthophoto in the right panel can be shown with transparent layers, written from the case's `product.npz` into
`<map>/cases/<case>/layers/` and listed in `layers.json`:

* **classes**: the provenance of each cell. R0 no station sees it, R1 measured, R2 measured with a caveat, R3 masked.
* **station of each cell** (owner): which station gives the cell, in the colour of its role (main, minus, plus).
* **building**, **masked**, **uncertain**: the cells the owner labels building; the cells masked (no station saw them clear, or
  a vehicle or person is kept); the cells no station sees clear, drawn from the frontal station.
* **hatched**: the orthophoto with the uncertain cells hatched instead of photographed, when the run wrote it.

The layers are written for every case a map shows. To add them to a map folder that already exists:

    python -m ofs3.live_map layers --run <run folder> --out <map folder>

A layer whose size differs from the orthophoto is left out with a printed note, never stretched.

### Right panel

Under the case bar a pinned strip says the case, how many are finished and the newest step. A new film step scrolls into view
and is lit; a scroll of the panel by the user pauses that, «Follow the newest step» resumes it. Each view check card starts with
what it does to the run: «Recorded only» when the view rule is not applied (or the station is not the main one), «Acts: the case
stops here» for a main station judged NOT_MAIN with the rule applied (`config.py` VIEW_C1, `run/batch.py`), «Passes» otherwise;
the bars fold under «why». «How it works» opens on the first visit only. The panel is `clamp(340px, 32vw, 480px)` wide (a bottom
sheet under 1000 px) and the map fit takes its real width.

## Targets card

The card chooses the targets in three ways, each one a form the run command line takes. A free estimate of frames and USD
follows, with the purchase command to copy.

* **Points**: while the card is open, a click on the map adds that point as a line; every `lat,lon` line is drawn as a numbered
  ring. A textarea or a CSV file (first column, or the first two when they are two numbers; the full rules are in `docs/USAGE.md`) is validated by the server and
  written to `targets.csv` in the output folder (replaced at each validation); the command of the free metadata walk is shown
  to copy: `python -m ofs3.run --out "<folder>" -- "<t1>" "<t2>"`. The targets follow `--`, so a target shaped like an option
  (a negative latitude) is read as a target, never as a flag.
* **Street**: two clicks are the ends; the side is left, right or both, seen travelling from the first click (the `--side` of
  `python -m ofs3.run street`). Both sides are two runs of the street command; the card shows them before any estimate, with
  `--from=` and `--to=` so a negative latitude is never read as an option.
* **Area**: a click is the centre and a second click sets the radius, at most `MAX_RADIUS_M` (1000 m). The run geocodes a typed
  street or neighbourhood name and walks `--radius-m` around the geocoder's centre, so the card asks for the name, shows
  `python -m ofs3.run --radius-m R -- "<name>"`, and after the estimate draws the geocoder's centre in blue next to the clicked
  one, with the distance; a name that is an address is one building, the radius not used. An area starts with a paid survey of
  its streets, so it is bought from a terminal.

«Estimate cost (free)» runs the free estimate on the server (free metadata calls, one estimate at a time) and shows the frames
and USD, then the purchase command to copy (`DATA_DIR` to fill in). The estimate needs `OFS3_GSV_API_KEY` in the environment of
the server.

### Street preview and warnings

In Street mode the line between the clicks is drawn with one dot every `STEP_M` (5 m, `config.STREET_STEP_M`), the points the
command will walk; each takes the panorama within `SNAP_M` (4 m), else within `WALK_FALLBACK_M` (10 m). The page reads these
numbers from `/rules`. After the estimate the stations it found are drawn, and a note warns when dots found no panorama or when a
station lies more than 12 m from the line (`OFF_LINE_WARN_M`): two clicks on buildings, or on another street, show at once. The
estimate runs each side in a temporary folder removed after reading, so the `network.json` the street command writes never
reaches the map folder.

## Saved inputs

Every input is saved in one file per user, `$OFS3_INPUTS` or `~/.ofs3/inputs.json`: `{"version": 1, "entries": [...]}`. An entry
is `points` (targets), `street` (from, to, sides) or `area` (name, radius_m), plus `id` (ten hex digits of the SHA-256 of the
content), `saved_at`, `last_used`, `source` (`page` or `cli`) and `command`. It is saved by the page (Estimate, Validate, Run, and a
confirmed paid run) and by the run command line (its typed points and areas, and `ofs3.run street`); `--no-save` saves
nothing. Two saves of one content are one entry that gets a new `last_used`. The targets card lists the entries, newest first; a
click draws the selection and loads it into the card, and Estimate, Run and Buy act on it as on a selection made now. Only what the user typed or clicked is stored; the panorama positions are
held in memory only.

From a terminal, `ofs3.run --inputs [FILE] [--pick ID|last]` runs one entry (`docs/USAGE.md`).

The file is safe to share between processes: every save takes a lock file (`inputs.json.lock`, retried up to 5 s, taken over
when older than 60 s), writes a temporary file of its own and moves it over the old one with `os.replace`, so two processes
saving together both end up in the file and a reader never sees half a file. A file that cannot be parsed is renamed
`inputs.json.broken_<stamp>` with a `[FALLBACK ALERT]`, never deleted, and a new list starts. A file that cannot be read at all
(another program holds it) is left as it is and nothing is saved until it can be read. The file keeps at most 500 entries; a
save past that moves the least recently used to `inputs.json.dropped` (one JSON line each) with an alert.

## Run from the map

A Run button on the map starts a run from the selection, one run at a time (`GET /run` gives the state and the last lines of the
child).

**Free part.** Serve the map with the frames the run may use:

    python -m ofs3.live_map serve --out <map folder> --owned <frames index> --data-dir <frames folder>

`--owned` lets «Run on owned frames» compose the chosen points, `--data-dir` (an acquisition data dir) one street side. The
server starts `python -m ofs3.live_map follow --map <map>/runs/<stamp>/map -- <run args>` in a child process, which serves the
run's own map on the next free port; the server reads the address it prints and the page moves there. Nothing is bought. The run still asks Street View for free metadata (`run/__main__.py`,
`run/street.py`), so the key must be in the server's environment and the map refuses to start the run without one.

**Paid part.** A paid run asks to confirm the payment, then runs to the end, on the user's machine. Every successful estimate of
points or of one street side carries a quote: the server keeps a token with the cap (the estimate's upper bound, survey frames
included, the same number as the text to copy) and sends the page the cap and the USD. «Buy and run from the map» asks inline
«Pay up to X USD for at most N frames?»; «Yes, pay and run» posts the token and the confirmation to `/run`. The server ignores any
number from the page, spends each quote once, and runs `python -m ofs3.run --buy --cap-frames N --data-dir FRAMES --out
<map>/runs/<stamp>/run` (or `run street --buy ...` for one side) to the end; then it replays that folder into
`<map>/runs/<stamp>/map` and serves it, and the page moves there. The page shows the last lines of the run meanwhile. `FRAMES`
is `serve --data-dir` when given, else `<map>/frames`. The Street View key (`OFS3_GSV_API_KEY`) must be in the server's
environment. A paid run has no live film, only the replay at its end. An area gets no quote: it stays a command to copy.

Every child the map starts carries `--no-map` and `--no-save`, and its output goes to `child_<n>.log` of its folder, so a paid run
never dies with the map.

## Errors: what the map says and what to do

When something fails, the map shows one red box: the title, the cause, «What to do», and the short server text plus the last lines of
the log folded under «details». The key never reaches the page: every log line is redacted.

The messages live in one catalogue, `live_map/errors.py` (`CATALOGUE`: code, title, cause, what to do). The server answers
`error_code` next to its `error` text. A log with no code of its own (an estimate, a run child) is classified by the texts the
package prints, first match wins:

| text in the log | code | what to do |
|---|---|---|
| `no API key: set` | key_missing | set `OFS3_GSV_API_KEY` in the terminal of the map (or in `.env.local`) and start the map again |
| `REQUEST_DENIED` | key_denied | in the Google Cloud console, check the key, that the Street View Static API is enabled and billing is on |
| `OVER_QUERY_LIMIT` | quota | wait a few minutes; check the quotas of the key |
| `TLS_ERROR` | tls | try another network; on a company network ask for its certificate to be installed in the system store |
| `NETWORK_ERROR`, `UNKNOWN_ERROR` | network | check the connection and try again |
| `CapExceeded` | cap_exceeded | nothing was bought; serve with a new `--data-dir`, or buy from a terminal with a larger `--cap-frames` |
| `DataDirLocked` | data_dir_locked | wait for the other purchase to end |
| `GeocodeError` | geocode_failed | type the name as on the street sign, with the city (names are geocoded in France), or select points or a street |
| `already holds events` | events_exist | choose a new folder for `--map` or `--out` |
| `follow never buys` | follow_refused | buy first, then follow on those frames |
| `ModuleNotFoundError` | missing_package | install the package again as `docs/ENVIRONMENT.md` says |
| `MemoryError` | memory | close other programs, run fewer targets at once |
| `TimeoutExpired` | estimate_timeout | estimate a shorter street or a smaller radius, or run the shown command in a terminal |
| `NO_PANORAMA` | no_panorama | click both ends on the road itself, or choose another place |

Other messages: **No free port** (close the terminals of old maps or pass `--port`), **Opened from the wrong address** (open the
address the terminal printed), **The map server does not answer** (look at the terminal of `serve`, then start it again with
the same command), **Estimate the cost first** (press Estimate again, then Buy), **A run is already going** (wait for it to end).
